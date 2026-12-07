"""Fit local Mask quality on Train, then run one frozen retrospective Val80 replay."""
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
from foreground_guard import (UNCERTAIN, QUALITY_FEATURES, LocalEvidence, candidate, evidence,
                              explain, quality, rect, reference)

CONFIG=HERE/'configs/experiment_protocol.json'
RUN=ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
TRAIN=VAL.parent/'train'
TRAIN_ARCHIVE=ROOT/'results/baseline3_v2_experiment/size_repair_v2/train_replay_cases.json'
C5_REVIEW=HERE.parent/'washer_interval_optimization/results/revised_protocol/val80_review_guard.csv'
MODES=('F0','F1','F2','F3')


def select_target(reference_result, raw_objects):
    if reference_result['status']!='REVIEW':
        return None
    checks=reference_result['inspection']
    if checks['foreground'].get('counts_complete',False):
        return None
    detected={o['detection_id']:o for o in raw_objects if o['class_id']==5}
    targets=[detected[o['detection_id']] for o in reference_result['objects']
             if o['detection_id'] in detected and o['class_id']==5
             and o['size_evidence']['conclusion'] in UNCERTAIN]
    return targets[0] if len(targets)==1 else None


def observe(study, frame, capture, raw, target, offsets):
    timing=Timing()
    start=perf_counter()
    try:
        masks,=study.predict_masks(frame,[target],timing)
        e=evidence(frame.shape[:2],capture,masks,target,raw['objects'],study.settings,study.native,offsets,study.config)
    except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as error:
        masks=None
        e=LocalEvidence('UNET_EVIDENCE_ERROR',{'error':str(error)})
    explanation = explain(capture,e,study.native.foreground.config['parameters']['minimum_area']) if e.metal is not None else None
    elapsed=(perf_counter()-start)*1000
    return masks,e,explanation,dict(aux_shared_ms=elapsed,**{k+'_ms':v*1000 for k,v in timing.seconds.items()
                                                          if k in ('roi_crop','unet_forward','mask_postprocess')})


def baseline(study, frame, counts):
    study.native.detector.synchronize()
    start=perf_counter()
    raw=study.native.detector.infer(frame,counts)
    study.native.detector.synchronize()
    yolo=(perf_counter()-start)*1000
    start=perf_counter()
    original,capture=reference(study.native,frame,raw,counts)
    v2=(perf_counter()-start)*1000
    return raw,original,capture,dict(yolo_ms=yolo,v2_ms=v2,total_ms=yolo+v2)


def paired_targets(train):
    truth=defaultdict(list)
    for row in read_csv(TRAIN/'ground_truth_objects.csv'):
        if row['ignore']!='1' and row['class_id']=='5':
            truth[row['image_id']].append([float(row[k]) for k in BOX])
    return truth


def develop(study, protocol, offsets, out, protected):
    rows={r['image_id']:r for r in read_csv(TRAIN/'ground_truth_images.csv')}
    assert all(r['split']=='train' for r in rows.values())
    annotated=paired_targets(rows)
    archive=sorted(load(TRAIN_ARCHIVE),key=lambda x:x['image_id'])
    selected, groups = [],set()
    for scope,quota in protocol['development_selection'].items():
        matches=[]
        for record in archive:
            name=record['image_id']
            group=rows[name]['scene_group_id']
            result=record['result']
            if group in groups or rows[name]['annotation_status']!='COMPLETE':
                continue
            props = {'clean_pass':record['truth']=='PASS' and result['status']=='PASS',
                     'washer_review':record['truth']=='PASS' and select_target(result,result['objects']) is not None,
                     'hard_fail':record['truth']=='FAIL' and result['status']=='FAIL' and result['non_catalogue_count']>0}
            if props[scope]:
                matches.append((scope,name,group))
                groups.add(group)
            if len(matches)==quota:
                break
        assert len(matches)==quota,(scope,len(matches))
        selected.extend(matches)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'development_scenes.csv',[dict(scope=s,image_id=n,scene_group=g) for s,n,g in selected])
    traces=[]
    for scope,name,group in selected:
        frame=load_image_bgr(str(TRAIN/'images'/name))
        raw,orig,capture,_=baseline(study,frame,reference_counts())
        if scope=='clean_pass':
            target=next((o for o in raw['objects'] if o['class_id']==5 and orig['status']=='PASS'
                         and any(iou([o[k] for k in BOX],b)>=.5 for b in annotated[name])),None)
        else:
            target=select_target(orig,raw['objects'])
        if target is None:
            traces.append(dict(scope=scope,image_id=name,scene_group=group,status=orig['status'],
                               reasons='|'.join(orig['inspection']['decision_failure_reasons']),
                               quality_reason='NO_ELIGIBLE_WASHER',features={}))
            continue
        _,e,x,_=observe(study,frame,capture,raw,target,offsets)
        traces.append(dict(scope=scope,image_id=name,scene_group=group,status=orig['status'],
                           quality_reason=e.reason,features=e.features,c5=e.c5_reason,explanation=x))
    fit=[r for r in traces if r['scope']=='clean_pass' and r['status']=='PASS' and not r['quality_reason']]
    assert len(fit)>=8,len(fit)
    limits={}
    for key in QUALITY_FEATURES:
        p05,q1,q3,p95=np.percentile([r['features'][key] for r in fit],[5,25,75,95])
        padding=1.5*(q3-q1)
        limits[key]=[max(0.,float(p05-padding)),min(1.,float(p95+padding))]
    save(out/'development_observations.json',traces)
    save(out/'freeze.json',dict(limits=limits,offsets=offsets,protocol_sha256=sha(CONFIG),
         c5_parameters_sha256=sha(ROOT/protocol['c5_frozen_parameters']),
         quality_fit_images=[r['image_id'] for r in fit],groups=len(groups),protected=protected,
         inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (TRAIN_ARCHIVE,TRAIN/'ground_truth_images.csv',
                 TRAIN/'ground_truth_objects.csv',SETTINGS,HERE/'scripts/foreground_guard.py',Path(__file__).resolve())}))
    print('Frozen Train quality limits',limits,'fit n=',len(fit),flush=True)


def save_visual(out, frame, raw, target, capture, masks, e):
    out.mkdir(parents=True)
    h,w=frame.shape[:2]
    base=cv2.resize(frame,capture.mask.shape[::-1],interpolation=cv2.INTER_AREA)
    rendered=base.copy()
    for obj in raw['objects']:
        ys,xs=rect(obj,capture.mask.shape,(h,w))
        color=(60,220,60) if obj['detection_id']==target['detection_id'] else (225,195,60)
        cv2.rectangle(rendered,(xs.start,ys.start),(xs.stop,ys.stop),color,1)
        cv2.putText(rendered,f"{obj['detection_id']}:ID{obj['class_id']}",(xs.start,ys.start-4),
                    cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    overlay=rendered.copy()
    if masks:
        roi,outer,hole=masks
        mask=np.zeros((h,w),np.uint8)
        mask[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=outer+hole
        mask=cv2.resize(mask,capture.mask.shape[::-1],interpolation=cv2.INTER_NEAREST)
        overlay[mask==1]=(.45*overlay[mask==1]+.55*np.array([50,210,45])).astype(np.uint8)
        overlay[mask==2]=(.45*overlay[mask==2]+.55*np.array([240,185,55])).astype(np.uint8)
        ok, image=cv2.imencode('.png',mask*100)
        assert ok
        image.tofile(str(out/'unet_washer_mask.png'))
    failed=rendered.copy()
    failed[capture.residual>0]=(.36*failed[capture.residual>0]+.64*np.array([55,55,238])).astype(np.uint8)
    explained=e.metal&capture.residual.astype(bool) if e.metal is not None else np.zeros(capture.mask.shape,bool)
    failed[explained]=(.3*failed[explained]+.7*np.array([55,220,0])).astype(np.uint8)
    stack=[]
    for idx,(x,y,ww,hh,area) in enumerate(capture.components[2][1:],1):
        if area<30:
            continue
        x,y,ww,hh=map(int,(x,y,ww,hh))
        cv2.rectangle(failed,(x,y),(x+ww,y+hh),(245,235,245),1)
        cv2.putText(failed,str(idx),(x,y-3),cv2.FONT_HERSHEY_SIMPLEX,.4,(235,235,235),1)
        l,t,r,b=max(0,x-20),max(0,y-20),min(base.shape[1],x+ww+20),min(base.shape[0],y+hh+20)
        crop=[]
        for source in (base,overlay,failed):
            panel=cv2.resize(source[t:b,l:r],(144,100),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,str(idx),(4,15),cv2.FONT_HERSHEY_SIMPLEX,.46,(235,0,0),1)
            crop.append(panel)
        stack.append(np.hstack(crop))
    images={'original_view':base,'yolo':rendered,'frozen_foreground_mask':capture.mask*255,
            'frozen_residual_mask':capture.residual*255,'failure_regions':failed,'unet_overlay':overlay}
    if stack:
        images['regions_zoom']=np.vstack(stack)
    for key,image in images.items():
        ok,buff=cv2.imencode('.png',image)
        assert ok
        buff.tofile(str(out/(key+'.png')))


def compare_raw(raw, archived):
    for actual,prior in zip(raw['objects'],archived,strict=True):
        assert (actual['detection_id'],actual['class_id'])==(prior['detection_id'],prior['class_id'])
        assert all(np.isclose(actual[k],prior[k],atol=1e-5,rtol=0) for k in (*BOX,'score'))


def val(study, out, annotated_out, protected):
    frozen=load(out/'freeze.json')
    assert frozen['protocol_sha256']==sha(CONFIG) and frozen['protected']==protected
    for path,digest in frozen['inputs'].items():
        assert sha(ROOT/path)==digest
    annotated_out.mkdir(parents=True,exist_ok=False)
    scoped={r['image_id'] for r in read_csv(C5_REVIEW)}
    cases=load_cases(ORDERS)
    assert all((VAL/'images'/r['image_id']).resolve().parent==(VAL/'images').resolve() for r in cases)
    snapshots={r['image_id']:r['objects'] for r in load(RUN/'frozen_yolo.json')}
    history={r['image_id']:r['result'] for r in load(RUN/'E0/predictions/diagnostics.json')['images']}
    result_rows,events=[],[]
    for i,case in enumerate(cases,1):
        name=case['image_id']
        frame=load_image_bgr(str(VAL/'images'/name))
        raw,orig,capture,base=baseline(study,frame,case['expected_counts'])
        compare_raw(raw,snapshots[name])
        old=history[name]
        assert all(orig[k]==old[k] for k in ('status','counts','non_catalogue_count','difference'))
        assert orig['inspection']['decision_review_reasons']==old['inspection']['decision_review_reasons']
        assert orig['inspection']['foreground']['residual_regions']==old['inspection']['foreground']['residual_regions']
        target=select_target(orig,raw['objects'])
        assert bool(target)==(name in scoped),(name,orig['inspection']['decision_review_reasons'])
        results={mode:(orig,'NO_ELIGIBLE_WASHER',0.0) for mode in MODES}
        timing=dict(aux_shared_ms=0.,roi_crop_ms=0.,unet_forward_ms=0.,mask_postprocess_ms=0.)
        if target:
            masks,e,x,timing=observe(study,frame,capture,raw,target,frozen['offsets'])
            q=quality(e,frozen['limits'])
            results['F1']=(orig,'DIAGNOSTIC_ONLY',timing['aux_shared_ms'])
            for mode in ('F2','F3'):
                start=perf_counter()
                final,reason=candidate(study.native,orig,target,e,x,mode,frozen['limits'])
                results[mode]=(final,reason,timing['aux_shared_ms']+(perf_counter()-start)*1000)
            events.append(dict(image_id=name,source=(VAL/'images'/name).relative_to(ROOT).as_posix(),
                image_sha256=sha(VAL/'images'/name),status=orig['status'],objects=raw['objects'],
                reasons=orig['inspection']['decision_review_reasons'],
                foreground=orig['inspection']['foreground']['reason'],target_id=target['detection_id'],
                mask_quality=q or 'PASS',quality_features=e.features,c5=e.dimensions,c5_status=e.c5_reason,
                explanation=x, original_residual_regions=orig['inspection']['foreground']['residual_regions']))
            save_visual(HERE/'overlays'/Path(name).stem,frame,raw,target,capture,masks,e)
        for mode,(result,reason,added) in results.items():
            validate_result(result,'baseline3',frame.shape)
            validate_pair(raw,orig,result,case['expected_counts'])
            assert all(result[k]==orig[k] for k in ('expected_counts','counts','non_catalogue_count','objects'))
            result_rows.append(dict(image_id=name,variant=mode,original=orig['status'],final=result['status'],
                                    decision_reason=reason, auxiliary_attempted=bool(target and mode!='F0'),
                                    auxiliary_ms=added,processing_ms=base['total_ms']+added,
                                    **{k:v if mode!='F0' else 0. for k,v in timing.items()},**base))
        if i%10==0:
            print(f'Val80 {i}/80',flush=True)
    assert len(cases)==80 and len(events)==len(scoped)==9
    save(annotated_out/'case_evidence.json',events)
    write_csv(annotated_out/'per_image.csv',result_rows)
    score(annotated_out,result_rows,history)
    save(annotated_out/'receipt.json',dict(freeze_sha256=sha(out/'freeze.json'),device=torch.cuda.get_device_name(),
         software=dict(torch=str(torch.__version__),opencv=cv2.__version__),
         baseline_status_residual_count_and_yolo_parity='PASS',mode_diagnostics=MODES,
         val_used_for_fitting=False,truth_loaded_after_decisions=True))


def score(out, rows, historical):
    truth={r['image_id']:r['ground_truth_label'] for r in read_csv(VAL/'ground_truth_images.csv')}
    by_id=defaultdict(list)
    for a in read_csv(VAL/'ground_truth_objects.csv'):
        if a['ignore']!='1':
            by_id[a['image_id']].append(a)
    true_id0=sum(r['class_id']=='0' for v in by_id.values() for r in v)
    recognized_id0=0
    for name,result in historical.items():
        if not result['objects'] or not by_id[name]:
            continue
        overlaps=np.array([[iou([o[k] for k in BOX],[float(g[k]) for k in BOX]) for g in by_id[name]]
                           for o in result['objects']])
        rr,cc=linear_sum_assignment(-np.where(overlaps>=.5,overlaps,0))
        recognized_id0+=sum(overlaps[i,j]>=.5 and result['objects'][i]['class_id']==0
                            and by_id[name][j]['class_id']=='0' for i,j in zip(rr,cc))
    scores=[]
    def latency(values):
        return np.percentile(values,[50,95]).tolist() if values else [None,None]
    for variant in MODES:
        current=[r for r in rows if r['variant']==variant]
        trials=[r for r in current if r['auxiliary_attempted']]
        counts=Counter((truth[r['image_id']],r['final']) for r in current)
        scores.append(dict(variant=variant,n=len(current),
            accuracy=(counts['PASS','PASS']+counts['FAIL','FAIL'])/len(current),
            False_PASS=counts['FAIL','PASS'],False_FAIL=counts['PASS','FAIL'],
            REVIEW=counts['FAIL','REVIEW']+counts['PASS','REVIEW'],
            correct_PASS=counts['PASS','PASS'], true_PASS=sum(l=='PASS' for l in truth.values()),
            correct_FAIL=counts['FAIL','FAIL'], true_FAIL=sum(l=='FAIL' for l in truth.values()),
            restored_PASS=sum(r['original']=='REVIEW' and r['final']=='PASS' and truth[r['image_id']]=='PASS' for r in current),
            ID0_localized=recognized_id0, true_ID0=true_id0,
            processing_median_p95_ms=latency([r['processing_ms'] for r in current]),
            targeted_processing_median_p95_ms=latency([r['processing_ms'] for r in current
                if any(q['image_id']==r['image_id'] and q['auxiliary_attempted'] for q in rows)]),
            auxiliary_attempts=len(trials),auxiliary_median_p95_ms=latency([r['auxiliary_ms'] for r in trials]),
            unet_forward_median_p95_ms=latency([r['unet_forward_ms'] for r in trials])))
    write_csv(out/'system_regression.csv',scores)
    write_csv(out/'per_image_scored.csv',[r|{'truth':truth[r['image_id']]} for r in rows])
    print(scores,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['develop','val'])
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    protocol=load(CONFIG)
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    assert sha(checkpoint)==settings['checkpoint_sha256']
    shield=protect(checkpoint)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    assert tuple(LABELS)==('washer_outer','washer_inner','screw_outer','screw_shaft')
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    study=SystemAblation(native,checkpoint,settings)
    offsets=load(ROOT/protocol['c5_frozen_parameters'])['offsets']
    # Train warm-ups are excluded from all latencies.
    for name in ('A001.jpg','A002.jpg'):
        frame=load_image_bgr(str(TRAIN/'images'/name))
        raw,_,capture,_=baseline(study,frame,reference_counts())
        target=next(o for o in raw['objects'] if o['class_id']==5)
        observe(study,frame,capture,raw,target,offsets)
    out=HERE/'results'/args.run_id
    if args.phase=='develop':
        develop(study,protocol,offsets,out,shield)
    else:
        val(study,out,out/'val80',shield)
    assert protect(checkpoint)==shield


if __name__=='__main__':
    main()
