"""Run A/B/C once with frozen Train gates and shared fresh v2 observations."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from scripts.stage3.unet.evaluate_system_ablation import ORDERS, SETTINGS, VAL, protect, validate_pair
from src.evaluator import iou
from src.improvements.unet_system_ablation import BOX, SystemAblation, Timing
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend, validate_result
from src.stage3.unet.annotations import LABELS
from src.work_orders import load_cases, reference_counts
from recovery import disagreement, execute, geometry_evidence, missing, native_measurement, supports_band, targets

PRIOR=ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
TRAIN=VAL.parent/'train/images'
NINE=HERE.parent/'foreground_guard_optimization/results/fg-20261206/val80/val80_case_audit.csv'
MODES=('A','B','C')
PHASES=('unet_forward_ms','roi_crop_ms','mask_postprocess_ms','unet_geometry_ms','foreground_rerun_ms','auxiliary_ms')


def run_variant(study,frame,raw,counts,original,baseline,capture,mode,frozen):
    started=perf_counter()
    requested=targets(raw,original,baseline,mode)
    phase=dict.fromkeys(PHASES,0.)
    if not requested:
        return original,capture,[],{},phase
    timing=Timing()
    try:
        masks=study.predict_masks(frame,requested,timing)
    except (RuntimeError,cv2.error,ValueError) as exc:
        phase['auxiliary_ms']=(perf_counter()-started)*1000
        return original,capture,[dict(detection_id=o['detection_id'],selection='UNET_INFERENCE_ERROR',error=str(exc))
                                 for o in requested],{},phase
    for key in ('unet_forward','roi_crop','mask_postprocess'):
        phase[key+'_ms']=timing.seconds[key]*1000
    topology, measured, conflicts, diagnostics, raw_masks={},dict(baseline),[],[],{}
    start=perf_counter()
    for obj,parts in zip(requested,masks,strict=True):
        idx,cid=obj['detection_id'],obj['class_id']
        try:
            e=geometry_evidence(study.native,frame,parts,obj,raw['objects'],study.settings,study.config,frozen)
        except (cv2.error,ValueError,np.linalg.LinAlgError) as exc:
            diagnostics.append(dict(detection_id=idx,class_id=cid,selection='UNET_GEOMETRY_ERROR',reason=str(exc)))
            continue
        raw_masks[idx]=(parts,e)
        guard=supports_band(study.native,e,cid)
        used='FROZEN_GEOMETRY'
        if not missing(baseline[idx]):
            if mode=='C' and not e.reason and e.raw and (issues:=disagreement(
                    baseline[idx],e.raw,cid,frozen['agreement'])):
                conflicts.append(f'object {idx}: DUAL_PROJECTED_GEOMETRY_CONFLICT {issues}')
                used='CONFLICT_REVIEW'
        elif not guard:
            topology[idx]=e
            measured[idx]=native_measurement(e,obj,parts[0])
            used=e.source
        else:
            used='NO_TRUSTED_REPLACEMENT'
        diagnostics.append(dict(detection_id=idx,class_id=cid,selection=used,
            shape_gate=e.reason or 'PASS',business_gate=guard or 'PASS',shape_features=e.shape_features,
            raw=e.raw,business=e.business,original_status=baseline[idx]['status'],
            original_reason=baseline[idx]['reason']))
    phase['unet_geometry_ms']=(perf_counter()-start)*1000
    result=original
    current=capture
    if topology:
        result,current,_,t=execute(study.native,frame,raw,counts,measured,topology,capture)
        phase['foreground_rerun_ms']=t['original_foreground_ms']
        # Any newly rejected or recategorized object leaves the original review untouched.
        if result['status']=='FAIL' or result['counts']!=original['counts']:
            result=original
            for row in diagnostics:
                if row['detection_id'] in topology:
                    row['integration']='ABANDONED_FROZEN_CATEGORY_PROTECTION'
    if conflicts:
        from copy import deepcopy
        result=deepcopy(result)
        result['inspection']['review_reasons'].extend(conflicts)
        result=study.native.rejudge(result,counts)
    phase['auxiliary_ms']=(perf_counter()-started)*1000
    return result,current,diagnostics,raw_masks,phase


def patch(base,mask,color):
    b=base.copy()
    on=mask!=0
    b[on]=(.45*b[on]+.55*np.asarray(color)).astype(np.uint8)
    return b


def overlay_scene(folder,frame,raw,original,results,stages):
    folder.mkdir(parents=True)
    h,w=frame.shape[:2]
    shape=original.mask.shape
    size=shape[::-1]
    scale=np.array(size)/[w,h]
    base=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
    cols=[('Original',base)]
    drawn=base.copy()
    for obj in raw['objects']:
        a,b=np.rint(np.array([obj[k] for k in BOX]).reshape(2,2)*scale).astype(int)
        cv2.rectangle(drawn,tuple(a),tuple(b),(80,220,80),1)
        cv2.putText(drawn,f"{obj['detection_id']}:ID{obj['class_id']}",tuple(a+[0,-4]),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(80,220,80),1)
    for obj,contours in stages.items():
        for contour in contours:
            cv2.polylines(drawn,[np.rint(np.array(contour)*scale).astype(np.int32)],True,(240,140,45),2)
    cols.append(('YOLO + trusted v2 contours',drawn))
    detected_mask=np.zeros(shape,np.uint8)
    for parts,_ in results['B'][3].values():
        roi,outer,hole=parts
        canvas=np.zeros((h,w),np.uint8)
        canvas[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=outer+hole
        mini=cv2.resize(canvas,size,interpolation=cv2.INTER_NEAREST)
        detected_mask=np.maximum(detected_mask,mini)
    cols.append(('B predicted contours',patch(patch(drawn,detected_mask==1,(50,210,55)),detected_mask==2,(235,100,60))))
    for mode in MODES:
        result,capture,*_=results[mode]
        union=np.zeros(shape,np.uint8)
        for support in capture.expanded.values():
            union|=support
        cols.append((f"{mode} support, {result['status']}",patch(drawn,union,(65,190,50))))
        cols.append((f'{mode} residual',patch(drawn,capture.residual,(45,55,245))))
        for name,array in [('support_mask',union),('residual_mask',capture.residual)]:
            ok,buff=cv2.imencode('.png',array.astype(np.uint8)*255)
            assert ok
            buff.tofile(str(folder/(mode+'_'+name+'.png')))
    views=[]
    for title,img in cols:
        out=cv2.resize(img,(378,504),interpolation=cv2.INTER_AREA)
        cv2.rectangle(out,(0,0),(378,30),(27,32,36),-1)
        cv2.putText(out,title,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
        views.append(out)
    board=np.vstack([np.hstack(views[i:i+3]) for i in range(0,9,3)])
    ok,buff=cv2.imencode('.jpg',board,[cv2.IMWRITE_JPEG_QUALITY,95])
    assert ok
    buff.tofile(str(folder/'comparison.jpg'))


def truth_id0(original):
    truth=defaultdict(list)
    for row in read_csv(VAL/'ground_truth_objects.csv'):
        if row['ignore']!='1':
            truth[row['image_id']].append(row)
    correct,n=0,sum(row['class_id']=='0' for a in truth.values() for row in a)
    for name,rows in truth.items():
        observed=original[name]['objects']
        if not rows or not observed:
            continue
        grid=np.array([[iou([r[k] for k in BOX],[float(t[k]) for k in BOX]) for t in rows] for r in observed])
        a,b=linear_sum_assignment(-np.where(grid>=.5,grid,0))
        correct+=sum(grid[i,j]>=.5 and observed[i]['class_id']==0 and rows[j]['class_id']=='0' for i,j in zip(a,b))
    return correct,n


def scoring(out,rows,history):
    truth={r['image_id']:r['ground_truth_label'] for r in read_csv(VAL/'ground_truth_images.csv')}
    known,n=truth_id0(history)
    table=[]
    for mode in MODES:
        selected=[r for r in rows if r['variant']==mode]
        stats=Counter((truth[r['image_id']],r['final']) for r in selected)
        correct_pass,correct_fail=stats['PASS','PASS'],stats['FAIL','FAIL']
        latency=np.percentile([r['processing_ms'] for r in selected],[50,95])
        good=lambda r:truth[r['image_id']]==r['final']
        table.append(dict(variant=mode,n=len(selected),accuracy=(correct_pass+correct_fail)/len(selected),
            false_pass=stats['FAIL','PASS'],false_fail=stats['PASS','FAIL'],
            review=sum(r['final']=='REVIEW' for r in selected),correct_PASS=correct_pass,correct_FAIL=correct_fail,
            ID0_rejected=known,ID0_labelled=n,recovered_PASS=sum(r['original']=='REVIEW' and r['final']=='PASS'
                and good(r) for r in selected),original_correct_regressions=sum(
                r['original']==truth[r['image_id']] and not good(r) for r in selected),
            unet_frames=sum(r['attempts']>0 for r in selected),reruns=sum(r['foreground_rerun_ms']>0 for r in selected),
            median_ms=float(latency[0]),p95_ms=float(latency[1])))
    write_csv(out/'system_regression.csv',table)
    write_csv(out/'per_image_results.csv',[r|{'truth':truth[r['image_id']]} for r in rows])
    return table


def val(run_id):
    base=HERE/'results'/run_id
    frozen=load(base/'freeze.json')
    assert all(sha(ROOT/p)==digest for p,digest in frozen['input_sha256'].items())
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    assert protect(checkpoint)==frozen['protected'] and sha(checkpoint)==settings['checkpoint_sha256']
    assert tuple(LABELS)==('washer_outer','washer_inner','screw_outer','screw_shaft')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    study=SystemAblation(native,checkpoint,settings)
    # Warm the model and the actual native operator on Train frames.
    for name in ('A001.jpg','A002.jpg'):
        frame=load_image_bgr(str(TRAIN/name))
        raw=native.detector.infer(frame,reference_counts())
        execute(native,frame,raw,reference_counts())
        study.predict_masks(frame,[next(o for o in raw['objects'] if o['class_id']==5)],Timing())
    snapshots={r['image_id']:r['objects'] for r in load(PRIOR/'frozen_yolo.json')}
    history={r['image_id']:r['result'] for r in load(PRIOR/'E0/predictions/diagnostics.json')['images']}
    scope={r['image_id'] for r in read_csv(NINE)}
    cases=load_cases(ORDERS)
    assert len(cases)==80 and len(scope)==9
    out=base/'val80'
    out.mkdir(exist_ok=False)
    all_rows,trace,residuals,source=[],[],[],[]
    for i,case in enumerate(cases,1):
        name,counts=case['image_id'],case['expected_counts']
        path=(VAL/'images'/name).resolve()
        assert path.parent==(VAL/'images').resolve()
        frame=load_image_bgr(str(path))
        native.detector.synchronize()
        started=perf_counter()
        raw=native.detector.infer(frame,counts)
        native.detector.synchronize()
        yolo=(perf_counter()-started)*1000
        started=perf_counter()
        original,capture,baseline,phase=execute(native,frame,raw,counts)
        baseline_ms=(perf_counter()-started)*1000
        for a,b in zip(raw['objects'],snapshots[name],strict=True):
            assert (a['detection_id'],a['class_id'])==(b['detection_id'],b['class_id'])
            assert all(abs(a[k]-b[k])<=1e-5 for k in (*BOX,'score'))
        h=history[name]
        assert all(original[k]==h[k] for k in ('status','counts','non_catalogue_count','difference'))
        assert original['inspection']['foreground']['residual_regions']==h['inspection']['foreground']['residual_regions']
        assert original['inspection']['decision_review_reasons']==h['inspection']['decision_review_reasons']
        outputs={'A':(original,capture,[],{},dict.fromkeys(PHASES,0.))}
        for mode in (('B','C') if i%2 else ('C','B')):
            outputs[mode]=run_variant(study,frame,raw,counts,original,baseline,capture,mode,frozen)
        for mode in MODES:
            result,new,events,_,times=outputs[mode]
            validate_result(result,'baseline3',frame.shape)
            validate_pair(raw,original,result,counts)
            assert result['counts']==original['counts'] and (original['status']=='REVIEW' or result['status']==original['status'])
            clear=result['inspection']['foreground']
            trace.append(dict(image_id=name,variant=mode,events=events,status=result['status'],
                decision_review_reasons=result['inspection']['decision_review_reasons'],
                supports=clear.get('measured_shape_support'),rewrite_groups=clear.get('retained_original_residual_groups',[]),
                residual_regions=clear.get('residual_regions',[])))
            all_rows.append(dict(image_id=name,variant=mode,original=original['status'],final=result['status'],
                attempts=len(events),accepted=sum(e.get('selection') in ('C5_ORIGINAL_BANDS','SCREW_MASK_SEEDED_V2_EXTERIOR') for e in events),
                yolo_ms=yolo,**phase,**times,processing_ms=yolo+baseline_ms+times['auxiliary_ms']))
            residuals.append(dict(image_id=name,variant=mode,observation_pixels=int(new.mask.sum()) if new.mask is not None else None,
                residual_pixels=int(new.residual.sum()) if new.residual is not None else None,
                qualifying_regions=len(clear.get('residual_regions',[])),
                retained_original_groups='|'.join(map(str,clear.get('retained_original_residual_groups',[]))),
                foreground_counts_complete=clear['counts_complete'],foreground_reason=clear['reason']))
        if name in scope:
            polygons={}
            for o in raw['objects']:
                idx=o['detection_id']
                if missing(baseline.get(idx)):
                    continue
                x1,y1,x2,y2=[o[k] for k in BOX]
                pad=max(24,round(max(x2-x1,y2-y1)*.35))
                polygons[idx]=[(np.array(x)+[max(0,int(x1)-pad),max(0,int(y1)-pad)]).tolist()
                              for x in baseline[idx]['contours_xy']]
            overlay_scene(base/'overlays'/Path(name).stem,frame,raw,capture,outputs,polygons)
            source.append(dict(image_id=name,path=path.relative_to(ROOT).as_posix(),sha256=sha(path)))
        if i%10==0:
            print(f'Val80 {i}/80',flush=True)
    table=scoring(out,all_rows,history)
    assert table[0]['accuracy']==.7875
    write_csv(out/'foreground_residuals.csv',residuals)
    write_csv(out/'latency.csv',[{k:v for k,v in r.items() if k.endswith('_ms') or k in ('image_id','variant','attempts')} for r in all_rows])
    write_csv(out/'nine_image_sources.csv',source)
    save(out/'evidence_trace.json',trace)
    assert protect(checkpoint)==frozen['protected']
    save(out/'receipt.json',dict(freeze_sha256=sha(base/'freeze.json'),original_prediction_parity='PASS',
        device=torch.cuda.get_device_name(),software={'torch':str(torch.__version__),'opencv':cv2.__version__},
        val_used_for_fitting=False,independent_test='NOT_AVAILABLE',reserved90='NOT_ACCESSED',
        hashes_unchanged=True,timing='From decoded frame through synchronized YOLO, v2, and fresh mode-specific auxiliary work'))
    print(table,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    val(args.run_id)
