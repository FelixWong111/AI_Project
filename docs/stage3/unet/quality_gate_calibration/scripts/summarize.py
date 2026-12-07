"""Export per-family calibration, old/new nine-case evidence and latency."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from develop import HERE, load, read_csv, table, sha


def metric_table(records):
    summary=[]
    for partition in ('fit','validation'):
        for family in sorted({r['family'] for r in records}):
            rows=[r for r in records if r['partition']==partition and r['family']==family and r['status']=='PAIRED']
            for representation in ('vector','reference','prediction','outer_overlap','child_overlap'):
                for key in sorted({k for r in rows for k in r[representation]}):
                    values=[float(r[representation][key]) for r in rows
                            if isinstance(r[representation].get(key),(int,float))]
                    if not values:
                        continue
                    a,b,c=np.percentile(values,[5,50,95])
                    summary.append(dict(partition=partition,family=family,representation=representation,metric=key,
                        n=len(values),mean=float(np.mean(values)),median=float(b),
                        std=float(np.std(values,ddof=1)) if len(values)>1 else None,p05=float(a),p95=float(c)))
    return summary


def plot(base,records):
    folder=base/'plots'
    folder.mkdir(exist_ok=True)
    for key in ('solidity','child_fraction'):
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharex=True)
        for ax,family in zip(axes,('legal_washer','id0_washer'),strict=True):
            region=[r for r in records if r['family']==family and r['status']=='PAIRED']
            pools=[[r[stage][key] for r in region if key in r[stage]] for stage in ('vector','reference','prediction')]
            joined=sum(pools,[])
            bins=np.linspace(min(joined)-.001,max(joined)+.001,19)
            for series,label,color in zip(pools,('Vector','Aligned annotation','U-Net'),('#8b8f9e','#23867a','#b95b3a'),strict=True):
                ax.hist(series,bins=bins,color=color,alpha=.54,label=f'{label} ({len(series)})')
            ax.set(title=family.replace('_',' '),ylabel='Matched targets',xlabel=key.replace('_',' '))
        axes[0].legend(fontsize=8)
        fig.savefig(folder/(key+'.png'),dpi=145)
        plt.close(fig)


def report(base):
    records=load(base/'paired_features.json')
    table(base/'metric_statistics.csv',metric_table(records))
    plot(base,records)
    v=base/'val80'
    if not v.is_dir():
        return
    prior_path=HERE.parent/'geometry_assisted_recovery/results/geo-recovery-20261206/val80/nine_measurement_values.csv'
    prior={r['image_id']:r for r in read_csv(prior_path)}
    e=load(v/'evidence_trace.json')
    residual={(r['image_id'],r['variant']):r for r in read_csv(v/'foreground_residuals.csv')}
    history={(r['image_id'],r['variant']):r for r in read_csv(v/'per_image_results.csv')}
    cases=[]
    stage_counts=Counter()
    for scene in (r for r in e if r['variant']=='B'):
        name=scene['image_id']
        for item in scene['events']:
            outcome=item['selection']
            q=item.get('shape_gate','')
            status=('GATE_REJECTED' if q.startswith('GATE:') else 'UNET_RUNTIME_ERROR' if outcome=='UNET_INFERENCE_ERROR'
                    else 'GEOMETRY_OR_SIZE_REJECTED' if outcome=='NO_TRUSTED_REPLACEMENT' else 'TRUSTED_SUPPORT')
            stage_counts[status]+=1
            if name not in prior or item.get('class_id')!=5:
                continue
            features=item.get('shape_features') or {}
            original=residual[name,'A']
            new=residual[name,'B']
            row=dict(image_id=name,old_gate=prior[name]['geometry_gate'],new_gate=q,
                outcome=status,downstream_reason=item.get('business_gate'),new_solidity=features.get('solidity'),
                new_child_fraction=features.get('child_fraction'),old_residual=original['residual_pixels'],
                new_residual=new['residual_pixels'],foreground_clear=new['foreground_counts_complete'],
                final=scene['status'],truth=history[name,'B']['truth'],
                review_reasons=' | '.join(scene['decision_review_reasons']))
            cases.append(row)
    assert len(cases)==9
    table(v/'nine_case_comparison.csv',cases)
    table(v/'stage_outcomes.csv',[dict(outcome=k,n=n) for k,n in stage_counts.items()])
    latency=[]
    for mode in ('A','B'):
        group=[r for r in history.values() if r['variant']==mode]
        keys=[k for k in group[0] if k.endswith('_ms')]
        for k in keys:
            values=[float(r[k]) for r in group if r[k] and float(r[k])>0]
            if values:
                a,b=np.percentile(values,[50,95])
                latency.append(dict(variant=mode,phase=k,n=len(values),median_ms=float(a),p95_ms=float(b)))
    table(v/'latency_summary.csv',latency)
    print(dict(stage_counts),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    report(HERE/'results'/parser.parse_args().run_id)
