"""Export observed REVIEW causes, stage accounting and controlled latency."""
import argparse
from collections import Counter

import cv2
import numpy as np

from residual import HERE, ROOT, REGIONS
from development_gate import load, read_csv, table


def detailed_components(run):
    val=run/'val80'
    source=read_csv(val/'residual_components.csv')
    masks={}
    for row in source:
        name=row['image_id']
        stem=row['residual_stage']
        key=name,stem
        if key not in masks:
            path=run/'diagnostics'/name.split('.')[0]/(stem+'_residual_mask.png')
            v=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)>0
            masks[key]=cv2.connectedComponentsWithStats(v.astype(np.uint8),connectivity=8)
        _,labels,stats,_=masks[key]
        i=int(row['component'])
        x,y,w,h,area=map(int,stats[i])
        assert area==int(row['area'])
        component=(labels[y:y+h,x:x+w]==i).astype(np.uint8)
        edges,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        row['perimeter_px']=float(sum(cv2.arcLength(c,True) for c in edges))
        row['compactness']=float(4*np.pi*area/(row['perimeter_px']**2)) if row['perimeter_px'] else None
    table(val/'residual_components.csv',source)
    summary=[]
    for key in sorted(masks):
        r=[x for x in source if (x['image_id'],x['residual_stage'])==key]
        summary.append(dict(image_id=key[0],residual_stage=key[1],
            components=len(r),area=sum(int(x['area']) for x in r),
            qualifying_components=sum(int(x['area'])>=30 for x in r),
            **{q:sum(int(x[q]) for x in r) for q in REGIONS}))
    table(val/'region_totals.csv',summary)
    manual,overlaps=[],[]
    for name,stem in sorted(masks):
        folder=run/'diagnostics'/name.split('.')[0]
        raw=cv2.imdecode(np.fromfile(folder/(stem+'_residual_mask.png'),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)>0
        record=load(ROOT/'geometry_oracle_15JSON'/(folder.name+'.json'))
        assert record['imagePath']==name
        scale=np.asarray(raw.shape[::-1])/np.array([record['imageWidth'],record['imageHeight']])
        shapes={r['label']:r['points'] for r in record['shapes'] if r['shape_type']=='polygon'
                and r['label'] in ('washer_outer','washer_inner')}
        assert set(shapes)=={'washer_outer','washer_inner'}
        outer,hole=(np.zeros(raw.shape,np.uint8) for _ in range(2))
        for dst,k in [(outer,'washer_outer'),(hole,'washer_inner')]:
            cv2.fillPoly(dst,[np.rint(np.array(shapes[k])*scale).astype(np.int32)],1)
        manual.append(dict(image_id=name,stage=stem,manual_metal=int((raw & (outer!=0) & (hole==0)).sum()),
                           manual_hole=int((raw & (hole!=0)).sum()),
                           manual_hole_inner_two_px=int((raw & (hole!=0) & (
                               cv2.distanceTransform(hole,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=2)).sum()),
                           outside_manual_outer=int((raw & (outer==0)).sum())))
        if stem=='original':
            for mode in ('R0','R1','R2','R3','R4'):
                path=folder/(mode+'_explained_residual_mask.png')
                e=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)>0
                overlaps.append(dict(image_id=name,mode=mode,explained=int(e.sum()),
                    manual_hole=int((e & (hole!=0)).sum()),manual_metal=int((e & (outer!=0) & (hole==0)).sum()),
                    outside_manual_outer=int((e & (outer==0)).sum())))
    table(val/'annotation_region_overlap.csv',manual)
    table(val/'explained_annotation_overlap.csv',overlaps)


def summarize(run_id):
    run=HERE/'results'/run_id
    out=run/'val80'
    detailed_components(run)
    history=load(out/'trace.json')
    rows=read_csv(out/'per_image_results.csv')
    measures=read_csv(out/'ablation_hole_masks.csv')
    summary=[]
    for tag in ('A','B','C','D0','D1','D2','D3'):
        group=[r for r in rows if r['variant']==tag]
        stages=list(dict.fromkeys(k for r in group for k in r if k.endswith('_ms')))
        for stage in stages:
            times=[float(r[stage]) for r in group if r[stage] and float(r[stage])>0]
            if times:
                a,b=np.percentile(times,[50,95])
                summary.append(dict(variant=tag,stage=stage,n=len(times),median_ms=float(a),p95_ms=float(b)))
    table(out/'latency_summary.csv',summary)
    previous=[r for r in history if r['variant']=='B']
    now={r['image_id']:r for r in history if r['variant']=='C'}
    reviews=[dict(image_id=r['image_id'],A=r['original'],B=r['final'],C=now[r['image_id']]['final'],
                  B_review=' | '.join(r['reasons']),C_review=' | '.join(now[r['image_id']]['reasons']),
                  B_residual=r['residual_remaining'],C_residual=now[r['image_id']]['residual_remaining'])
             for r in previous if r['original']=='REVIEW']
    assert len(reviews)==15 and sum(r['B']=='REVIEW' for r in reviews)==11
    table(out/'original_reviews_and_recovery.csv',reviews)
    scores=[]
    for mode in ('D0','D1','D2','D3'):
        group=[r for r in history if r['variant']==mode]
        attempts=sum(r['washer_attempts'] for r in group)
        mask=[r for r in measures if mode in r['scheme'].split('_')]
        region=[r for r in group if r['washer_attempts']]
        gate=sum(r['hole_gate_pass'] for r in region)
        support=sum(r['takeover'] for r in region)
        fg=sum(bool(r['foreground_clear']) for r in region)
        scores.append(dict(mode=mode,matched_polygon_cases=len(mask),
            **{k:float(np.mean([float(r[k]) for r in mask])) for k in ('iou','dice','boundary_f1')},
            washer_attempts=attempts,gate_pass=gate,trusted_support=support,foreground_pass=fg,
            correct_PASS=sum(r['final']=='PASS' for r in region)))
    table(out/'d_ablation_stage_summary.csv',scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    summarize(parser.parse_args().run_id)
