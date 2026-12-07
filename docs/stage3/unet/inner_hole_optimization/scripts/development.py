"""Fit and validate H0–H5 only on baseline development scene groups."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from inner_hole import CAL, HERE, ROOT, BOX, GRID, METHODS, binary, check_features, predict, rasterize, shape_features
from develop import ARCH, SIZE, SETTINGS, dev_path, load, matched, partitions, protect, save, sha, table
from src.improvements.unet_system_ablation import SystemAblation
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend
from src.stage3.unet.metrics import measure_mask

PREVIOUS=CAL/'results/calibrated-20261206'


def grade(pair,ref):
    outer,inner=(measure_mask(a,b) for a,b in zip(pair,ref,strict=True))
    return dict(inner_iou=inner['iou'],inner_dice=inner['dice'],inner_precision=inner['precision'],
                inner_recall=inner['recall'],inner_boundary_f1=inner['boundary_f1'],
                inner_area_error=(inner['predicted_area_px']-inner['truth_area_px'])/max(1,inner['truth_area_px']),
                outer_iou=outer['iou'],outer_boundary_f1=outer['boundary_f1'])


def choose(rows,probes):
    def score(key):
        selected=[r for r in rows if r['partition']=='fit' and r['class_id']==5 and r['probe']==key]
        groups=sorted({r['group'] for r in selected})
        return tuple(float(np.mean([np.mean([f(r) for r in selected if r['group']==g]) for g in groups]))
                     for f in (lambda r:r['inner_boundary_f1'],lambda r:r['inner_iou'],
                               lambda r:-abs(r['inner_area_error'])))
    return max(probes,key=score)


def hardware():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    assert sha(checkpoint)==settings['checkpoint_sha256']
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    return SystemAblation(native,checkpoint,settings),checkpoint


def input_pairs():
    rows=[r for r in partitions() if r['family'].endswith('washer')]
    objects={x['image_id']:[{k:o[k] for k in (*BOX,'score','detection_id')}|{'class_id':o['detector_class_id']}
             for o in x['result']['objects']] for x in load(ARCH)}
    objects.update({x['image_id']:x['raw_objects'] for x in load(SIZE) if x['split']=='development'})
    by_image=defaultdict(list)
    for r in rows:
        by_image[r['image_id']].append(r)
    for name,group in by_image.items():
        peers=objects.get(name,[])
        matches=matched(group,peers,.5)
        for row in group:
            vote=matches.get(row['instance_id'])
            yield row,peers,vote


def main(run_id):
    out=HERE/'results'/run_id
    out.mkdir(parents=True,exist_ok=False)
    old=load(PREVIOUS/'freeze.json')['limits']['5']
    study,checkpoint=hardware()
    before=protect(checkpoint)
    metrics_rows,times,missing=[],[],[]
    blobs={}
    probes={**{f'H1_{v:.2f}':('base',v,False) for v in GRID},'H0':('base',.5,False),
             'H2':('clahe',.5,False),'H3':('hi',.5,False),'H4':('base',.5,True)}
    for row,peers,match in input_pairs():
        key={k:row[k] for k in ('image_id','instance_id','class_id','group','partition')}
        if match is None:
            missing.append(key|{'reason':'NO_REAL_YOLO_MATCH'})
            continue
        detected,iou=match
        obj=detected|{'class_id':5}
        frame=load_image_bgr(str(dev_path(row)))
        cache={}
        # Separate warm-up from the small sample size latency comparison.
        if not times:
            for side in (192,256):
                predict(study,frame,obj,side)
        for mode,side,enhanced in [('base',192,False),('clahe',192,True),('hi',256,False)]:
            roi,p,ms,peak=predict(study,frame,obj,side,enhanced)
            cache[mode]=(roi,p,rasterize(row,roi))
            times.append(key|dict(input=mode,side=side,forward_ms=ms,incremental_peak_mib=peak))
        base=cache['base'][2]
        for k,(mode,t,clean) in probes.items():
            roi,p,ref=cache[mode]
            candidate=binary(roi,p,t,clean)
            metrics_rows.append(key|dict(probe=k,match_iou=iou,**grade(candidate,ref),
                common_reference_iou=measure_mask(candidate[1],base[1])['iou']))
        blobs[row['instance_id']]=(row,peers,obj,cache)
    h1=choose(metrics_rows,['H1_0.50',*[f'H1_{x:.2f}' for x in GRID if x!=.50]])
    top_source=choose(metrics_rows,['H0','H2','H3'])
    parameters={'H0':probes['H0'],'H1':probes[h1],**{k:probes[k] for k in ('H2','H3','H4')},
                'H5':(probes[top_source][0],probes[h1][1],True)}
    outcomes=[]
    feature_fit=[]
    for row,peers,obj,cache in blobs.values():
        key={k:row[k] for k in ('image_id','instance_id','class_id','group','partition')}
        frame=load_image_bgr(str(dev_path(row)))
        base=binary(*cache['base'][:2])
        for label,(mode,t,clean) in parameters.items():
            roi,p,reference=cache[mode]
            o,h=binary(roi,p,t,clean)
            raw=grade((o,h),reference)
            # Deployment experiments retain H0's outer channel in every variant.
            h&=base[0]
            roi0=cache['base'][0]
            reason,f=shape_features(frame,roi0,base[0],h,obj,peers,old)
            outcomes.append(key|dict(probe=label,**raw,hybrid_inner_iou=measure_mask(h,cache['base'][2][1])['iou'],
                                      structural_reason=reason,features=f))
            if label=='H0' and row['partition']=='fit' and row['class_id']==5:
                origin=cache['base'][2]
                ref_reason,ref_features=shape_features(frame,roi0,*origin,obj,peers,old)
                if not ref_reason:
                    feature_fit.append(ref_features)
    selected=choose(outcomes,list(METHODS))
    assert len(feature_fit)>=5
    # Bound the exceptional path using paired reference shape and observed
    # edge evidence. The previous area band remains the normal path.
    ratios=[p['child_fraction'] for p in feature_fit]
    low,high=np.percentile(ratios,[25,75])
    chosen_fit=[x['features']['child_fraction'] for x in outcomes if x['probe']==selected and
                x['partition']=='fit' and x['class_id']==5 and not x['structural_reason'] and x['inner_iou']>=.9]
    new=dict(max_center_offset_ratio=float(min(.12,np.percentile([p['center_offset_ratio'] for p in feature_fit],95)+.02)),
             area_guard=[float(min(low-3*(high-low),min(chosen_fit,default=low),old['child_fraction'][0])),
                         float(max(high+3*(high-low),max(chosen_fit,default=high),old['child_fraction'][1]))],
             min_edge_contrast=float(np.percentile([p['boundary_contrast_median'] for p in feature_fit],10)))
    for r in outcomes:
        f=r.pop('features')
        r['old_gate']=r['structural_reason'] or ('HOLE_RATIO' if not old['child_fraction'][0]<=f['child_fraction']<=old['child_fraction'][1] else 'PASS')
        r['new_gate']=r['structural_reason'] or check_features(f,old['child_fraction'],new) or 'PASS'
        r.update(f)
    hold=[r for r in outcomes if r['partition']=='validation' and r['class_id']==5]
    get=lambda m:[r for r in hold if r['probe']==m]
    baseline=get('H0')
    candidate=get(selected)
    kept=sum(r['new_gate']=='PASS' for r in candidate)
    hold_iou=np.mean([r['inner_iou'] for r in candidate])-np.mean([r['inner_iou'] for r in baseline])
    # Never promote a method with meaningful independent overlap degradation.
    enabled=(len(candidate)>=5 and hold_iou>=-.01 and kept>=sum(r['old_gate']=='PASS' for r in baseline)
             and not any(r['new_gate']=='PASS' and r['inner_iou']<.80 for r in candidate))
    table(out/'threshold_grid.csv',metrics_rows)
    table(out/'development_comparison.csv',outcomes)
    table(out/'development_forward.csv',times)
    table(out/'missing_yolo.csv',missing)
    freeze=dict(parameters=parameters,inner_gate=new,selected=selected,old_limits=old,validation_ready=bool(enabled),
        reference_count=len(feature_fit),held_legal=len(candidate),held_iou_delta=float(hold_iou),
        held_gate_pass=kept,held_old_gate_pass=sum(r['old_gate']=='PASS' for r in baseline),
        protected=before,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (
            PREVIOUS/'freeze.json',ARCH,SIZE,Path(__file__).resolve(),HERE/'scripts/inner_hole.py')})
    assert protect(checkpoint)==before
    save(out/'freeze.json',freeze)
    print({k:v for k,v in freeze.items() if k not in ('protected','inputs')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    main(args.run_id)
