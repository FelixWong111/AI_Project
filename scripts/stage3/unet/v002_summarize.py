"""Summarize v002 run evidence across all seeds and render learning curves."""
from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.unet.v002_evaluate import OUT, GEOMETRY, METRICS
from scripts.stage3.unet.v002_train_suite import NAMES, RUNS
from src.stage3.unet import annotations as db


def combine(values, *, lower_is_better=False):
    values=[v for v in values if v is not None]
    if not values:return dict(n=0,mean=None,sd=None,best=None,worst=None)
    best,worst=(min,max) if lower_is_better else (max,min)
    return dict(n=len(values),mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)) if len(values)>1 else None,
                best=float(best(values)),worst=float(worst(values)))


def generate():
    summaries=[db.read_json(p) for p in sorted((OUT/'evaluations').glob('*/summary.json'))]
    by_key=defaultdict(list)
    for s in summaries:by_key[s['key']].append(s)
    assert set(by_key)=={'A','B','C','pilot','ablation_1','ablation_2'}
    assert all(len(v)==(1 if k=='pilot' else 3) for k,v in by_key.items())
    groups=[]
    per_seed=[]
    geo=[]
    lat=[]
    trainings=[]
    issues=[]
    for key,runs in by_key.items():
        for run in runs:
            training=run['training']
            trainings.append(dict(model=key,seed=run['seed'],parameters=training['parameters'],
                trainable=training.get('trainable_parameters',training['parameters']),epochs=training['epochs'],
                best_epoch=training['best_epoch'],train_seconds=training['seconds'],peak_gpu_bytes=training['peak_gpu_bytes'],
                checkpoint_bytes=run['checkpoint_bytes'],conv_macs=run['conv_macs'],checkpoint=run['checkpoint'],
                val_roi_dice=training['best_val_macro_dice']))
        for mode in ('oracle_box','predicted_box'):
            for scope in ('all','matched'):
                axes=('channels','shaft_by_family','scenes','macro_channels','overall')
                for axis in axes:
                    data=[r[mode][scope][axis] for r in runs]
                    if axis in ('macro_channels','overall'):
                        data=[{axis:d} for d in data]
                    for name in sorted(set().union(*(set(d) for d in data))):
                        for metric in (*METRICS,'micro_iou','micro_dice','micro_precision','micro_recall'):
                            values=[d.get(name,{}).get(metric) for d in data]
                            if all(v is None for v in values):continue
                            groups.append(dict(model=key,box_mode=mode,scope=scope,axis=axis,name=name,metric=metric,**combine(values)))
                            for run,value,d in zip(runs,values,data):
                                per_seed.append(dict(model=key,seed=run['seed'],box_mode=mode,scope=scope,axis=axis,name=name,
                                                     metric=metric,value=value,support=d.get(name,{}).get('n')))
            for dim in GEOMETRY:
                g=[r[mode]['geometry']['by_dimension'][dim] for r in runs]
                for metric in ('reference_n','paired_n','mae','rmse','signed_mean','max_abs'):
                    geo.append(dict(model=key,box_mode=mode,dimension=dim,metric=metric,
                                    **combine([x[metric] for x in g],lower_is_better=metric in ('mae','rmse','max_abs'))))
            geo.append(dict(model=key,box_mode=mode,dimension='all',metric='geometry_reliable',
                            **combine([r[mode]['geometry']['reliable'] for r in runs])))
            for r in runs:
                folder=OUT/'evaluations'/f"{key}_{r['seed']}"
                cases=db.read_json(folder/f'{mode}_instances.json')
                for obj in cases:
                    if obj['label']!='screw_shaft':continue
                    issues.append(dict(model=key,seed=r['seed'],box_mode=mode,instance_id=obj['instance_id'],family=obj['family'],
                        matched=obj['matched'],precision=obj['precision'],recall=obj['recall'],boundary_f1=obj['boundary_f1'],
                        head_fp_px=obj['shaft_fp_on_head'],neighbor_fp_px=obj['shaft_fp_on_annotated_neighbors'],
                        fragments=obj['shaft_components_over_1pct'],total_fp_px=obj['fp']))
        if key in NAMES:
            for i,b in enumerate(runs[0]['benchmark']):
                for phase in ('preprocess','forward','postprocess','total'):
                    for metric in ('mean','median','p95','max'):
                        lat.append(dict(model=key,n_rois=b['n_rois'],strategy=b['strategy'],phase=phase,metric=metric,
                            **combine([r['benchmark'][i]['latency_ms'][phase][metric] for r in runs],lower_is_better=True)))
                lat.append(dict(model=key,n_rois=b['n_rois'],strategy=b['strategy'],phase='gpu',metric='peak_allocated_bytes',
                    **combine([r['benchmark'][i]['peak_allocated_bytes'] for r in runs],lower_is_better=True)))
    for filename,rows in [('model_metrics',groups),('per_seed_metrics',per_seed),('geometry_metrics',geo),
                          ('latency_metrics',lat),('training_metrics',trainings),('shaft_failures',issues)]:
        db.write_csv(OUT/(filename+'.csv'),rows)
    frozen={r['instance_id']:r for r in db.read_json(OUT/'frozen_geometry.json')['instances']}
    comparisons=[]
    for key,runs in by_key.items():
        if key not in NAMES:continue
        for r in runs:
            measured=db.read_json(OUT/'evaluations'/f"{key}_{r['seed']}"/'predicted_box_geometry.json')
            for d in GEOMETRY:
                pair=[(a['signed_errors'][d],b['signed_errors'][d]) for a in measured
                      if (b:=frozen[a['instance_id']])['prediction_geometry']['status']=='MEASURED_CANDIDATE'
                      and a['prediction_geometry']['status']=='MEASURED_CANDIDATE'
                      and a['reference_status']=='MEASURED_CANDIDATE' and d in a['signed_errors'] and d in b['signed_errors']]
                comparisons.append(dict(model=key,seed=r['seed'],dimension=d,reliable_common_n=len(pair),
                    unet_mae_px=float(np.mean([abs(a) for a,_ in pair])) if pair else None,
                    frozen_mae_px=float(np.mean([abs(b) for _,b in pair])) if pair else None))
    db.write_csv(OUT/'paired_geometry_metrics.csv',comparisons)
    print('Summaries saved for',len(summaries),'model checkpoints',flush=True)
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for key,run_name in NAMES.items():
        fig,axes=plt.subplots(3,3,figsize=(12,8),sharex='row')
        for i,row in enumerate(by_key[key]):
            history=db.read_csv(RUNS/run_name/f"seed_{row['seed']}"/'epochs.csv')
            for a,metric in zip(axes[i],('loss','dice','iou')):
                x=[int(r['epoch']) for r in history]
                for prefix,color in [('train','#1765a8'),('val','#ce571c')]:
                    a.plot(x,[float(r[prefix+'_'+metric]) for r in history],label=prefix,color=color)
                a.axvline(row['training']['best_epoch'],color='#777777',linewidth=.8,linestyle='--')
                a.set_title(f"Seed {row['seed']} / {metric.title()}")
                a.grid(alpha=.15)
        axes[0,0].legend()
        fig.tight_layout()
        fig.savefig(OUT/f'{key}_training_curves.png',dpi=130)
        plt.close(fig)


if __name__=='__main__':
    generate()
