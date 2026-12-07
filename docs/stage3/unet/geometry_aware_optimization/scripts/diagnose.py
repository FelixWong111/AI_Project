"""Summarize measure-to-mask relationships and candidate decision limits."""
import argparse
from collections import defaultdict

import numpy as np

from extract import HERE,CONF,load
from matrix import table,nominal
from scripts.stage3.evaluate_geometry_oracle import read_csv


def correlation(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>=3 and np.ptp(x)>1e-8 and np.ptp(y)>1e-8 else None


def main(out):
    cfg=load(CONF)
    records=load(out/'measurements_cache.json')
    groups=defaultdict(list)
    for r in records:
        for m,b in r['c0'].items():
            if b['status']!='MEASURED':
                continue
            k=cfg['dimensions'][m]; n=nominal(r,m,cfg)
            polygon=r['polygon'].get(k)
            fit=r['geometry'].get('outer' if m=='W1' else 'inner',{})
            groups[m].append(dict(instance=r['instance'],specimen=r['specimen'],cid=r['cid'],module=m,
                iou=r['mask_metrics'][m]['iou'],boundary_f1=r['mask_metrics'][m]['boundary_f1'],
                ellipse_axis_ratio=fit.get('axis_ratio'),ellipse_fit_rms=fit.get('rms_fraction'),
                inner_outer_center_offset_mm=r['geometry'].get('center_offset_mm'),
                abs_nominal=abs(b['value']-n) if n is not None else None,
                abs_polygon=abs(b['value']-polygon) if polygon is not None else None))
    dest=out/'results'
    table(dest/'mask_geometry_association.csv',[r for group in groups.values() for r in group])
    stats=[]
    for m,g in groups.items():
        for label in ('abs_nominal','abs_polygon'):
            for feature in ('iou','boundary_f1','ellipse_axis_ratio','ellipse_fit_rms','inner_outer_center_offset_mm'):
                s=[r for r in g if r[label] is not None and r[feature] is not None]
                stats.append(dict(module=m,reference=label,feature=feature,n=len(s),
                    specimens=len({r['specimen'] for r in s}),
                    pearson_r=correlation([r[feature] for r in s],[r[label] for r in s])))
    table(dest/'mask_geometry_correlations.csv',stats)
    singles=read_csv(dest/'individual_comparison.csv')
    rank=[r for r in read_csv(dest/'combination_ranking.csv') if r['fold']=='leave_scene_out']
    best=[]
    for q,m in zip('ABCD',('W1','W2','S1','S2')):
        cohort=[r for r in singles if r['fold']=='leave_scene_out' and r['module']==m and r['class_id']=='ALL']
        base=next(r for r in cohort if r['method']=='C0')
        for key in ('nominal','polygon'):
            eligible=[r for r in cohort if r[key+'_mae'] and r[key+'_n']==base[key+'_n']]
            value=min(float(r[key+'_mae']) for r in eligible)
            ties=[r['method'] for r in eligible if abs(float(r[key+'_mae'])-value)<1e-8]
            best.append(dict(question=q,measure=key,methods=' | '.join(ties),mae=value,
                             scope='DESCRIPTIVE_LEAVE_SCENE; UNPROVEN_FOR_INDEPENDENT_SPECIMEN'))
    for q,groups in [('E',{'C0','C1','C2','C5'}),('F',{'C0','C3','C4','C10'}),('G',set())]:
        options=[r for r in rank if not groups or r['design'] in groups]
        value=min(float(r['dimension_equal_mean_relative_ae']) for r in options)
        ties=[r['design'] for r in options if abs(float(r['dimension_equal_mean_relative_ae'])-value)<1e-8]
        best.append(dict(question=q,measure='equal_dimension_relative_ae',methods=' | '.join(ties),score=value,
                         scope='NESTED_LEAVE_SCENE; UNPROVEN_FOR_INDEPENDENT_SPECIMEN'))
    if not any(int(x['promoted']) for x in read_csv(dest/'system_comparison.csv')):
        best.append(dict(question='H',methods='NOT_READY',scope='NO_ELIGIBLE_VAL80_AUXILIARY_PROMOTION'))
    table(dest/'best_methods.csv',best)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    main(HERE/'runs'/a.run_id)
