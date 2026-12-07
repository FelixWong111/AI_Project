"""Aggregate the held-out H0–H5 and the complete frozen A/B/C result."""
import argparse
from collections import Counter
import numpy as np
from development import HERE, load, table
from develop import read_csv


def summarize(run_id):
    base=HERE/'results'/run_id
    rows=read_csv(base/'development_comparison.csv')
    scores=[]
    for split in ('fit','validation'):
        for cid in ('5','0'):
            for variant in ('H0','H1','H2','H3','H4','H5'):
                subset=[r for r in rows if r['partition']==split and r['class_id']==cid and r['probe']==variant]
                summary=dict(partition=split,class_id=cid,method=variant,n=len(subset))
                if subset:
                    for key in ('inner_iou','inner_dice','inner_precision','inner_recall','inner_boundary_f1',
                                'inner_area_error','outer_iou','outer_boundary_f1','hybrid_inner_iou'):
                        values=np.array([float(r[key]) for r in subset])
                        summary[key]=float(np.mean(values if key!='inner_area_error' else np.abs(values)))
                    summary['old_gate_pass']=sum(r['old_gate']=='PASS' for r in subset)
                    summary['new_gate_pass']=sum(r['new_gate']=='PASS' for r in subset)
                scores.append(summary)
    table(base/'method_summary.csv',scores)
    phase=[]
    timings=read_csv(base/'development_forward.csv')
    for key in ('base','clahe','hi'):
        q=[r for r in timings if r['input']==key]
        d=np.percentile([float(r['forward_ms']) for r in q],[50,95])
        phase.append(dict(input=key,n=len(q),median_ms=float(d[0]),p95_ms=float(d[1]),
            median_incremental_gpu_mib=float(np.median([float(r['incremental_peak_mib']) for r in q]))))
    table(base/'development_latency_summary.csv',phase)
    val=base/'val80'
    if not val.exists():
        return
    rows=read_csv(val/'per_image_results.csv')
    latency=[]
    for variant in ('A','B','C'):
        scope=[r for r in rows if r['variant']==variant]
        for key in [x for x in scope[0] if x.endswith('_ms')]:
            data=[float(r[key]) for r in scope if r[key] and float(r[key])>0]
            if data:
                a,b=np.percentile(data,[50,95])
                latency.append(dict(variant=variant,stage=key,n=len(data),median_ms=float(a),p95_ms=float(b)))
    table(val/'latency_summary.csv',latency)
    traces=load(val/'evidence_trace.json')
    dets=[]
    for v in ('B','C'):
        counts=Counter()
        for r in traces:
            if r['variant']!=v:
                continue
            for e in r['events']:
                if e.get('class_id')!=5:
                    continue
                gate=e.get('shape_gate','')
                gpass=not gate.startswith('GATE:')
                accept=e['selection']=='C5_ORIGINAL_BANDS'
                counts.update({'candidates':1,'hole_gate_pass':int(gpass),'trusted_support':int(accept),
                               'foreground_recovered':int(accept and r['status']=='PASS')})
                dets.append(dict(image_id=r['image_id'],variant=v,gate=gate,selection=e['selection'],
                    dimension_gate=e.get('business_gate'),status=r['status'],residual_regions=len(r['residual_regions']),
                    remaining_reasons=' | '.join(r['decision_review_reasons'])))
        print(v,dict(counts))
    table(val/'hole_stage_trace.csv',dets)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    summarize(parser.parse_args().run_id)
