"""Render standalone figures and a few representative inspection overlays."""
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_washer_data import GEO, HERE, load, read_csv, table
from run_experiment import RESULTS, BANDS

CLASS = {'5':'ID5 legal','0':'ID0 small'}
COLORS = {'5':'#16715d','0':'#ad5034'}
MEASURES = ('C0','C5')
PARTITIONS = ('development','holdout')


def observed(rows, method, dimension, category, subset):
    return np.array([r[f'{method}_{dimension}'] for r in rows if r['partition']==subset
                     and r['truth_id']==category and r[f'{method}_{dimension}'] is not None])


def draw_distributions(rows, directory):
    for dimension in ('outer','inner'):
        fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained',sharex=True,sharey=True)
        samples = [r[m+'_'+dimension] for r in rows for m in MEASURES
                   if r[m+'_'+dimension] is not None and r['partition']!='quarantine']
        bins=np.linspace(min(samples)-.05,max(samples)+.05,22)
        for i,split in enumerate(PARTITIONS):
            for j,method in enumerate(MEASURES):
                ax=axes[i,j]
                for cid in CLASS:
                    a=observed(rows,method,dimension,cid,split)
                    ax.hist(a,bins=bins,alpha=.65,color=COLORS[cid],label=f'{CLASS[cid]} (n={len(a)})')
                ax.set(title=f'{split.title()} · {method}',ylabel='Measured views')
        axes[0,0].legend()
        fig.supxlabel(f'Projected {dimension} diameter (mm)')
        fig.savefig(directory/f'{dimension}_diameter_distribution.png',dpi=155)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained',sharey=True)
        for ax,split in zip(axes,PARTITIONS):
            values=[observed(rows,method,dimension,cid,split) for method in MEASURES for cid in CLASS]
            boxes=ax.boxplot(values,tick_labels=[f'{m}\n{CLASS[c]}' for m in MEASURES for c in CLASS],
                             patch_artist=True)
            for box,cid in zip(boxes['boxes'],('5','0')*2):
                box.set_facecolor(COLORS[cid])
                box.set_alpha(.45)
            ax.set(title=split.title(),ylabel='Projected diameter (mm)')
        fig.savefig(directory/f'{dimension}_diameter_boxplot.png',dpi=155)
        plt.close(fig)


def size_space(rows, directory):
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained',sharex=True,sharey=True)
    for method,ax in zip(MEASURES,axes):
        for subset,shape in zip(PARTITIONS,('o','^')):
            for category in CLASS:
                x=observed(rows,method,'outer',category,subset)
                y=observed(rows,method,'inner',category,subset)
                ax.scatter(x,y,marker=shape,label=f'{CLASS[category]} · {subset}',
                           color=COLORS[category],alpha=.72)
        ax.set(title=method,xlabel='Projected outer diameter (mm)',ylabel='Projected inner diameter (mm)')
    axes[0].legend(fontsize=8,loc='lower right')
    fig.savefig(directory/'two_dimensional_size_space.png',dpi=155)
    plt.close(fig)


def scene_views(rows, directory):
    fig,axes=plt.subplots(2,1,figsize=(10,5.5),sharex=True,layout='constrained')
    measured=[r for r in rows if r['partition']!='quarantine']
    for dimension,ax in zip(('outer','inner'),axes):
        for i,r in enumerate(measured,1):
            before,after=(r[m+'_'+dimension] for m in MEASURES)
            color=COLORS[r['truth_id']]
            mark='^' if r['partition']=='holdout' else 'o'
            if before is None:
                ax.plot(i,.03,marker='x',color=color,transform=ax.get_xaxis_transform())
                continue
            ax.plot([i,i],[before,after],color=color,alpha=.4)
            ax.plot(i,before,marker=mark,mec=color,mfc='white',ms=4)
            ax.plot(i,after,marker=mark,color=color,ms=4)
        ax.set_ylabel(f'{dimension.title()} (mm)')
    ax.set_xlabel('Capture order · circle development · triangle holdout · × unmeasurable')
    fig.suptitle('Paired views · open C0 · filled C5 · green legal · orange wrong')
    fig.savefig(directory/'scene_size_profiles.png',dpi=155)
    plt.close(fig)


def intervals(rows,directory):
    freeze=load(RESULTS/'freeze.json')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for dim,ax in zip(('outer','inner'),axes):
        old=BANDS['5'][dim+'_diameter']
        for i,m in enumerate(MEASURES):
            band=freeze['rules'][m][dim]
            ax.hlines(i,old['min_mm'],old['max_mm'],color='#8f98a1',lw=9,alpha=.5,label='Frozen band' if i==0 else '')
            ax.hlines(i,band['low'],band['high'],color='#1e55a0',lw=3,label='Empirical band' if i==0 else '')
            for c in CLASS:
                x=observed(rows,m,dim,c,'holdout')
                ax.scatter(x,np.full(len(x),i+.16),color=COLORS[c],alpha=.7,s=13,label=CLASS[c] if i==0 else '')
        ax.set(yticks=[0,1],yticklabels=MEASURES,ylim=(-.3,1.45),xlabel=f'Projected {dim} diameter (mm)')
    axes[0].legend(fontsize=8,loc='lower right')
    fig.savefig(directory/'interval_comparison.png',dpi=155)
    plt.close(fig)


def policies(directory):
    rows=[r for r in read_csv(RESULTS/'holdout_policy_comparison.csv') if r['scope']=='ALL_ROI_ROUTES']
    labels=['Frozen','A outer','B inner','C strict','D assisted','E projection','E distance']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained',sharey=True)
    for ax,m in zip(axes,MEASURES):
        rr=[r for r in rows if r['method']==m]
        ax.bar(np.arange(7)-.17,[int(r['ID5_PASS'])/int(r['ID5_n']) for r in rr],.33,
               color=COLORS['5'],label='ID5 accepted')
        ax.bar(np.arange(7)+.17,[int(r['ID0_FAIL'])/int(r['ID0_n']) for r in rr],.33,
               color=COLORS['0'],label='ID0 rejected')
        ax.set(xticks=np.arange(7),xticklabels=labels,ylim=(0,1.1),title=m)
        ax.tick_params(axis='x',rotation=34)
    axes[0].set_ylabel('Fraction of all held views')
    axes[0].legend()
    fig.savefig(directory/'decision_comparison.png',dpi=155)
    plt.close(fig)


def overlays(rows):
    for cid, folder in [('5','id5'),('0','id0_small_washer')]:
        scope=[r for r in rows if r['truth_id']==cid and r['annotation_quality']=='ACCEPTED_POLYGON'
               and (GEO/'overlays/washer'/Path(r['image_id']).with_suffix('.png')).is_file()]
        readouts=sorted(scope,key=lambda r:(r['C0_outer'] is None,r['C0_outer'] or 0))
        exemplars=[readouts[0],readouts[len(readouts)//2],readouts[-1]]
        target=HERE/'overlays'/folder
        target.mkdir(parents=True,exist_ok=True)
        for r in exemplars:
            png=Path(r['image_id']).with_suffix('.png')
            copyfile(GEO/'overlays/washer'/png,target/png)


def paired_cv_error(rows):
    lookup={r['image_id']:r for r in rows}
    values=defaultdict(list)
    for r in load(RESULTS/'development_predictions.json'):
        ref=lookup[r['image_id']]
        if r['policy']!='original' or r['outer_mm'] is None or ref['annotation_quality']!='ACCEPTED_POLYGON':
            continue
        for dim in ('outer','inner'):
            for unit, key in [('operator_polygon',f'polygon_{dim}_mm'),
                              ('nominal_projection',f'{dim}_diameter_ground_truth')]:
                values[r['method'],r['truth_id'],dim,unit].append(r[dim+'_mm']-float(ref[key]))
    for cid in CLASS:
        for dim in ('outer','inner'):
            for unit in ('operator_polygon','nominal_projection'):
                assert len(values['C0',cid,dim,unit])==len(values['C5',cid,dim,unit])
    table(RESULTS/'paired_development_cv_errors.csv',[
        dict(method=m,truth_id=c,dimension=d,comparison=ref,n=len(e),bias=np.mean(e),
             MAE=np.mean(np.abs(e)),RMSE=np.sqrt(np.mean(np.square(e))),P95_error=np.percentile(np.abs(e),95))
        for (m,c,d,ref),e in sorted(values.items())])


if __name__=='__main__':
    plots=HERE/'plots'
    plots.mkdir(exist_ok=True)
    data=load(RESULTS/'washer_measurements.json')
    draw_distributions(data,plots)
    size_space(data,plots)
    scene_views(data,plots)
    intervals(data,plots)
    policies(plots)
    overlays(data)
    paired_cv_error(data)
