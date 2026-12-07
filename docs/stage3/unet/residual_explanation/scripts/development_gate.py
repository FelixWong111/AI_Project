"""Learn the residual band from paired development Polygons and freeze R0–R4."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy

import cv2
import numpy as np

from residual import HERE, ROOT, MODES, box_plane, build_regions, explain, photometry, plane
from development import PREVIOUS, dev_path, hardware, input_pairs, load, protect, save, sha, table
from develop import read_csv
from inner_hole import BOX, binary, predict, rasterize
from recovery import execute
from src.evaluator import iou
from src.models.baseline1.features import load_image_bgr
from src.models.baseline3.inference import _observations

H3=HERE.parent/'inner_hole_optimization/results/holes-20261206'
TRAIN=ROOT/'datasets/mechanical_components_v2/public/train'


def reference_profile(data,minimum):
    # One vote per existing split group, to avoid dominating the fit with
    # repeated views of the same small speciality group.
    by_group=defaultdict(list)
    for row in data:
        by_group[row['group']].append(row)
    g=lambda key:[np.median([r[key] for r in group]) for group in by_group.values() if group]
    return dict(band_px=float(max(1.,np.ceil(np.percentile(g('outer_offset_p95'),95)))),
                min_gradient=float(np.percentile(g('gradient_p25'),25)),
                polarity=-1 if np.median(g('edge_signed_median'))<0 else 1,
                min_core_fraction=float(max(.5,np.percentile(g('dominant_coverage'),25))),
                minimum_abs_diff=40,component_min_area=minimum)


def fit_evidence(item):
    row,r,photo,manual,base,peers,natural=item
    ref_o,ref_h=manual
    supported=ref_o & ~ref_h & r.owner & ~r.peer
    edge=supported & (r.outer_distance<=3)
    gap=supported & ~r.outer
    labels,stats=base.components[1:3]
    parts=np.bincount(labels[r.metal],minlength=len(stats))
    valid=(parts>0)&(stats[:,4]>=30)
    valid[0]=False
    return dict(group=row['group'],image_id=row['image_id'],
        outer_offset_p95=float(np.percentile(r.outer_distance[gap],95)) if gap.any() else 1.,
        gradient_p25=float(np.percentile(photo[2][edge],25)) if edge.any() else 0.,
        edge_signed_median=float(np.median(photo[1][edge])) if edge.any() else 0.,
        dominant_coverage=float(np.max(parts[valid]/stats[valid,4])) if valid.any() else .5)


def annotate_natural(raw,name,gt):
    declared=gt.get(name,[])
    counts=Counter(x['class_id'] for x in declared)
    anomalies=[x for x in declared if x['class_id']=='0' or counts[x['class_id']]>1]
    return [x | {'localized':any(iou([o[k] for k in BOX],[float(x[k]) for k in BOX])>=.5
                                 for o in raw['objects'])} for x in anomalies]


def evidence(study,row,peers,match,gt):
    detected,_=match
    frame=load_image_bgr(str(dev_path(row)))
    raw=_observations([[o[k] for k in (*BOX,'score','class_id')] for o in peers],*frame.shape[1::-1])
    # A targeted empty measurement provides a common development residual for
    # all R variants, including natural failures already covered by v2.
    counts={str(i):int(raw['counts'][str(i)]) for i in range(1,6)}
    _,_,baseline,_=execute(study.native,frame,raw,counts)
    idx=detected['detection_id']
    shadow=deepcopy(baseline)
    if idx in shadow:
        shadow[idx].update(status='UNMEASURABLE',reason='RESEARCH_SUPPORT_WITHHELD',dimensions={},contours_xy=[])
    result,capture,_,_=execute(study.native,frame,raw,counts,shadow)
    fg=result['inspection']['foreground']
    if capture.mask is None:
        return None
    obj=detected|{'class_id':5}
    roi,p,*_=predict(study,frame,obj)
    hi,q,*_=predict(study,frame,obj,256)
    o,_=binary(roi,p)
    _,h=binary(hi,q)
    h&=o
    r=build_regions(capture.mask.shape,frame.shape[:2],obj,raw['objects'],(roi,o,h))
    m=tuple(plane(a,roi,capture.mask.shape,frame.shape[:2]) for a in rasterize(row,roi))
    if not m[0].any() or not r.outer.any() or not r.hole.any():
        return None
    anomalies=annotate_natural(raw,row['image_id'],gt)
    natural=np.zeros(r.outer.shape,bool)
    for d in anomalies:
        natural|=box_plane({k:float(d[k]) for k in BOX},r.outer.shape,frame.shape[:2],False)
    declared=dict(count=len(anomalies),missed=sum(not a['localized'] for a in anomalies),mask=natural)
    return row,r,photometry(study.native.foreground,frame,fg),m,capture,raw,declared


def evaluate(item,profile):
    x,r,photo,(outer,hole),a,_,natural=item
    annotation=outer&~hole
    records=[]
    for mode in MODES:
        expl,remaining,_=explain(mode,a.residual,a.components,r,photo,profile)
        records.append(dict(image_id=x['image_id'],instance_id=x['instance_id'],partition=x['partition'],
            scene_group=x['group'],class_id=x['class_id'],variant=mode,
            input_source='ORIGINAL_FROZEN_FOREGROUND_WITH_TARGET_SUPPORT_WITHHELD',
            natural_extra_boxes=natural['count'],unlocalized_extra_boxes=natural['missed'],
            original_px=int(a.residual.sum()),explained_px=int(expl.sum()),remaining_px=int(remaining.sum()),
            within_manual_metal=int((expl&annotation).sum()),inside_manual_hole=int((expl&hole).sum()),
            overlap_extra_box_outside_manual_metal=int((expl&natural['mask']&~annotation).sum()),
            outside_manual_outer=int((expl&~outer).sum())))
    return records


def main(run_id):
    run=HERE/'results'/run_id
    run.mkdir(parents=True,exist_ok=False)
    native,checkpoint=hardware()
    before=protect(checkpoint)
    gt=defaultdict(list)
    for row in read_csv(TRAIN/'ground_truth_objects.csv'):
        if str(row['ignore'])!='1':
            gt[row['image_id']].append(row)
    cached=[]
    omitted=[]
    for row,peers,matched in input_pairs():
        if matched is None:
            omitted.append(dict(image_id=row['image_id'],instance_id=row['instance_id'],partition=row['partition'],reason='NO_YOLO_ROI'))
            continue
        result=evidence(native,row,peers,matched,gt)
        if result is None:
            omitted.append(dict(image_id=row['image_id'],instance_id=row['instance_id'],partition=row['partition'],reason='NO_FOREGROUND_OR_VALID_MASK'))
            continue
        cached.append(result)
        if len(cached)%5==0:
            print('Development pairs',len(cached),flush=True)
    fitted=[fit_evidence(item) for item in cached if item[0]['partition']=='fit' and item[0]['class_id']==5]
    groups={r['group'] for r in fitted}
    assert len(groups)>=3 and len(fitted)>=5
    profile=reference_profile(fitted,native.native.foreground.config['parameters']['minimum_area'])
    rows=[r for item in cached for r in evaluate(item,profile)]
    counts=Counter()
    for r in rows:
        if r['partition']=='fit' and r['class_id']==5:
            counts[r['variant']]+=r['within_manual_metal']-2*(r['inside_manual_hole']+r['outside_manual_outer'])
    # Select only a variant whose fitted explanation keeps all known
    # non-metal challenge regions and all natural extra-box evidence.
    viable=[mode for mode in ('R1','R3','R2','R4') if all(
             r['inside_manual_hole']==0 and r['overlap_extra_box_outside_manual_metal']==0
             for r in rows if r['partition']=='fit' and r['variant']==mode)]
    selected=max(viable,key=lambda mode:counts[mode],default='R0')
    hold=[r for r in rows if r['partition']=='validation' and r['variant']==selected]
    checked=bool(hold) and all(r['inside_manual_hole']==0 and r['overlap_extra_box_outside_manual_metal']==0 for r in hold)
    operational=selected if checked else 'R0'
    table(run/'development_comparison.csv',rows)
    table(run/'development_fitted_features.csv',fitted)
    table(run/'development_missing_pairs.csv',omitted)
    freeze=dict(profile=profile,selected=selected,operational=operational,fit_groups=len(groups),
        validation_cases=len(hold),validation_protected_pass=checked,
        validation_unlocalized_extra_boxes=sum(r['unlocalized_extra_boxes'] for r in hold),protected=before,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in (
            H3/'freeze.json', PREVIOUS/'freeze.json', HERE/'scripts/residual.py', HERE/'scripts/development_gate.py')})
    save(run/'freeze.json',freeze)
    assert protect(checkpoint)==before
    print({k:v for k,v in freeze.items() if k not in ('protected','sources')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    main(args.run_id)
