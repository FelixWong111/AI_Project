"""Summarize frozen measurements and gate any fitting before reading regression."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from scripts.stage3.unet.interval_feasibility import OUT, BOX
from src.evaluator import iou

CURRENT = ROOT/'models/release/baseline3/selection.json'
VAL = ROOT/'datasets/mechanical_components_v2/public/validation'
VAL_RUN = ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
ACCEPT, REJECT = 'WITHIN_DEVELOPMENT_BAND','OUTSIDE_DEVELOPMENT_BAND'
DIMS = ('underhead_length','thread_major_diameter','outer_diameter','inner_diameter','across_flats')


def good(row,method):
    return row['methods'][method]['status']=='MEASURED_CANDIDATE'


def dat(row,method,dimension):
    return row['methods'][method]['dimensions'][dimension]['mm_estimate']


def stats(values):
    a=np.asarray(values,float)
    if not len(a):
        return {'n':0}
    q=np.percentile(a,[0,5,25,50,75,95,100])
    low,high=q[2]-1.5*(q[4]-q[2]),q[4]+1.5*(q[4]-q[2])
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,
        **dict(zip(('min','p05','p25','median','p75','p95','max'),q.tolist())),
        iqr=float(q[4]-q[2]),tukey_outliers=int(((a<low)|(a>high)).sum()))


def decision(r,method):
    # T0 leaves the nut on the frozen v2 geometry path.
    if r['family']==4 and method=='T0':
        method='v2'
    elif method=='T0':
        method='unet'
    codes=[x[0] for x in r['methods'][method]['challenged'].values()]
    return 'ACCEPT' if ACCEPT in codes else 'REJECT' if codes and all(c==REJECT for c in codes) else 'REVIEW'


def measure_summary(out,records):
    band=load(CURRENT)['bands']
    splits=sorted({r['split'] for r in records})
    specimens=sorted({r['specimen'] for r in records})
    distribution, paired, verdicts, per_view, challenges=[],[],[],[],[]
    for r in records:
        row={k:r[k] for k in ('split','image_id','specimen','scene_id','truth_id','raw_class_id','roi_route','legacy_source')}
        for method in ('v2','unet'):
            m=r['methods'][method]
            row[method+'_status']=m['status']
            row[method+'_reason']=m['reason']
            row.update({f'{method}_{d}_mm':m['dimensions'].get(d,{}).get('mm_estimate') for d in DIMS})
            for k,(c,fields,_) in m['challenged'].items():
                challenges.append(dict(split=r['split'],image_id=r['image_id'],specimen=r['specimen'],
                    truth_id=r['truth_id'],raw_class_id=r['raw_class_id'],method=method,challenge=k,
                    conclusion=c,out_dimensions='|'.join(fields),roi=r['roi_route']))
        per_view.append(row)
    for split in splits:
        for specimen in specimens:
            scope=[r for r in records if r['split']==split and r['specimen']==specimen]
            f=scope[0]['family']
            truth=scope[0]['truth_id']
            for method in ('v2','T0'):
                actual='v2' if method=='v2' or f==4 else 'unet'
                decision_counts=Counter(decision(r,method) for r in scope)
                wrong=[r for r in scope if not truth and decision(r,method)=='ACCEPT']
                verdicts.append(dict(split=split,specimen=specimen,truth_id=truth,method=method,n=len(scope),
                    measured=sum(good(r,actual) for r in scope),accepted=decision_counts['ACCEPT'],
                    rejected=decision_counts['REJECT'],review=decision_counts['REVIEW'],
                    wrong_accept_also_raw_id0=sum(r['raw_class_id']==0 for r in wrong),
                    wrong_accept_no_yolo=sum(r['raw_class_id'] is None for r in wrong)))
            for dim in band[str(f)]:
                for method in ('v2','unet') if f!=4 else ('v2',):
                    vals=[dat(r,method,dim) for r in scope if good(r,method)]
                    slots=band[str(f)][dim]
                    distribution.append(dict(split=split,specimen=specimen,truth_id=truth,dimension=dim,method=method,
                        total=len(scope),outside_point_band=sum(not slots['min_mm']<=v<=slots['max_mm'] for v in vals),
                        **stats(vals)))
                pp=[r for r in scope if r['roi_route']=='FROZEN_YOLO' and good(r,'v2') and good(r,'unet')]
                if pp:
                    delta=[dat(r,'unet',dim)-dat(r,'v2',dim) for r in pp]
                    paired.append(dict(split=split,specimen=specimen,truth_id=truth,dimension=dim,**stats(delta)))
    for name,rows in [('measurements',per_view),('challenge_decisions',challenges),
                      ('specimen_decisions',verdicts),('distribution',distribution),('paired_delta',paired)]:
        # DictWriter on sparse statistical rows needs a stable union of keys.
        fields=list(dict.fromkeys(k for r in rows for k in r))
        write_csv(out/(name+'.csv'),[{k:r.get(k) for k in fields} for r in rows])
    return dict(distribution=distribution,paired=paired,verdicts=verdicts)


def plots(out,records):
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bands=load(CURRENT)['bands']
    fig,ax=plt.subplots(6,2,figsize=(11,16))
    panels=[(cid, f'ID {cid}', [r for r in records if r['truth_id']==cid]) for cid in (1,2,3,5)]
    for cid,specimen in ((1,'03'),(5,'05')):
        panels.append((cid,f'ID 0 specimen {specimen} vs ID {cid}',
                       [r for r in records if r['specimen'].endswith(specimen)]))
    for (cid,title,scope),axes in zip(panels,ax):
        for d,a in zip(bands[str(cid)],axes):
            by_method={m:[dat(r,m,d) for r in scope if good(r,m)] for m in ('v2','unet')}
            edges=np.histogram_bin_edges(by_method['v2']+by_method['unet'],bins=9)
            for method,color in [('v2','#13679a'),('unet','#d76c2a')]:
                vals=by_method[method]
                if vals:
                    a.hist(vals,bins=edges,histtype='step',lw=2,color=color,label=method)
            z=bands[str(cid)][d]
            a.axvspan(z['min_mm'],z['max_mm'],color='#7bb58c',alpha=.16)
            a.set_title(f'{title} · {d}')
            a.set_xlabel('Projected mm')
            a.legend()
    fig.tight_layout()
    fig.savefig(out/'histograms.png',dpi=130)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for a,d in zip(ax.flat,DIMS):
        groups=[];labels=[]
        for sid in sorted({r['specimen'] for r in records}):
            for method in ('v2','unet'):
                vals=[dat(r,method,d) for r in records if r['specimen']==sid and good(r,method)
                      and d in r['methods'][method]['dimensions']]
                if vals:
                    groups.append(vals);labels.append(sid[-2:]+' '+method)
        a.boxplot(groups,tick_labels=labels)
        a.tick_params(axis='x',rotation=30)
        a.set_title(d)
        a.set_ylabel('Projected mm')
    fig.tight_layout()
    fig.savefig(out/'specimen_boxplots.png',dpi=130)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8),sharex='row',sharey='row')
    for i,(dims,classes) in enumerate([(DIMS[:2],(1,2,3)),(DIMS[2:4],(5,))]):
        for j,method in enumerate(('v2','unet')):
            a=ax[i,j]
            from matplotlib.patches import Rectangle
            for cid in classes:
                b=[bands[str(cid)][d] for d in dims]
                lo=[item['min_mm'] for item in b]
                a.add_patch(Rectangle(lo,*[item['max_mm']-l for item,l in zip(b,lo)],
                                      facecolor='#63a47d',alpha=.13,edgecolor='black'))
            for sid in sorted({r['specimen'] for r in records}):
                pairs=[tuple(dat(r,method,d) for d in dims) for r in records if r['specimen']==sid and good(r,method)
                       and all(d in r['methods'][method]['dimensions'] for d in dims)]
                if pairs:
                    a.scatter(*zip(*pairs),s=17,label=f'Specimen {sid[-2:]}')
            a.set(xlabel=dims[0]+' (projected mm)',ylabel=dims[1]+' (projected mm)',title=method)
            a.autoscale_view()
            a.legend(fontsize='small')
    fig.tight_layout()
    fig.savefig(out/'size_space.png',dpi=130)
    plt.close(fig)


def val_confirmation(out):
    summary=load(VAL_RUN/'summary.json')
    models={tag:summary['modes'][tag] for tag in ('E0','E1','E2','E4')}
    truth={}
    for item in read_csv(VAL/'ground_truth_objects.csv'):
        truth.setdefault(item['image_id'],[]).append(item)
    checks=[]
    catalogue=[]
    scopes=load(VAL_RUN/'frozen_yolo.json')
    bands=load(CURRENT)['bands']
    original={r['image_id']:r['result'] for r in load(VAL_RUN/'E0/predictions/diagnostics.json')['images']}
    diagnostics={r['image_id']:r['result'] for r in load(VAL_RUN/'E2/predictions/diagnostics.json')['images']}
    by_id={r['image_id']:r for r in load(VAL_RUN/'E2/predictions/replacement_trace.json')}
    for scene in scopes:
        name=scene['image_id']
        labels=truth.get(name,[])
        dets=scene['objects']
        mat=np.array([[iou([o[k] for k in BOX],[float(g[k]) for k in BOX]) for g in labels] for o in dets])
        if not dets or not labels:
            continue
        rr,cc=linear_sum_assignment(-np.where(mat>=.5,mat,0))
        locked=set(by_id[name]['locked_id0'])
        for i,j in zip(rr,cc):
            if mat[i,j]<.5:
                continue
            raw, gt=dets[i],labels[j]
            idx=raw['detection_id']
            found=next(o for o in diagnostics[name]['objects'] if o['detection_id']==idx)
            event=next((e for e in by_id[name]['events'] if e['detection_id']==idx),{})
            cid=int(gt['class_id'])
            if cid in (1,2,3,5) and cid==raw['class_id'] and event.get('size')=='APPLIED':
                old=next(o for o in original[name]['objects'] if o['detection_id']==idx)
                m0=old['size_evidence'].get('measurement',{})
                m1=event['proposed_measurement']
                for dim,b in bands[str(cid)].items():
                    a=m0.get('dimensions',{}).get(dim,{}).get('mm_estimate')
                    v=m1['dimensions'][dim]['mm_estimate']
                    catalogue.append(dict(image_id=name,detection_id=idx,class_id=cid,dimension=dim,
                        frozen_mm=a,unet_mm=v,new_point_outside=not b['min_mm']<=v<=b['max_mm'],
                        old_point_outside=a is not None and not b['min_mm']<=a<=b['max_mm'],
                        originally_measured=m0.get('status')=='MEASURED_CANDIDATE',
                        unet_conclusion=found['size_evidence']['conclusion']))
            if cid!=0:
                continue
            checks.append(dict(image_id=name,object_id=gt['object_id'],raw_class=raw['class_id'],
                frozen_lock=idx in locked,t0_size_source=event.get('size','NOT_APPLIED'),
                size_conclusion=found['size_evidence']['conclusion'],final_class=found['class_id'],
                image_status=diagnostics[name]['status']))
    write_csv(out/'val80_true_id0_trace.csv',checks)
    write_csv(out/'val80_legal_dimension_trace.csv',catalogue)
    details={}
    baseline={r['image_id']:r['status'] for r in read_csv(VAL_RUN/'E0/predictions/images.csv')}
    for tag in models:
        current={r['image_id']:r['status'] for r in read_csv(VAL_RUN/tag/'predictions/images.csv')}
        for n in baseline:
            details.setdefault(n,{'image_id':n})[tag]=current[n]
    write_csv(out/'val80_decisions.csv',list(details.values()))
    grouped={}
    for cid in (1,2,3,5):
        for dim in bands[str(cid)]:
            r=[x for x in catalogue if x['class_id']==cid and x['dimension']==dim]
            matches=[x for x in r if x['originally_measured']]
            grouped[f'{cid}/{dim}']=dict(applied=len(r), unet_point_outside=sum(x['new_point_outside'] for x in r),
                paired=len(matches), paired_v2_outside=sum(x['old_point_outside'] for x in matches),
                paired_unet_outside=sum(x['new_point_outside'] for x in matches),
                paired_delta=stats([x['unet_mm']-x['frozen_mm'] for x in matches]))
    return dict(cached=models,val80_legal=grouped, val80_true_id0_matched=len(checks),
                t0_true_id0_size_accepted=sum(x['size_conclusion']==ACCEPT and not x['frozen_lock'] for x in checks),
                t0_true_id0_frozen_locked=sum(x['frozen_lock'] for x in checks))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('development','regression'))
    parser.add_argument('run_dir',type=Path)
    args=parser.parse_args()
    out=args.run_dir.resolve()
    if out.parent!=OUT:
        parser.error('Use a size interval run directory')
    dev=load(out/'development.json')
    receipt=out/'fit_decision.json'
    if args.phase=='development':
        if receipt.exists():
            raise FileExistsError(receipt)
        summary=measure_summary(out,dev)
        plots(out,dev)
        save(receipt,dict(status='FEASIBILITY_ONLY_NOT_FIT',
            reason='One known physical specimen per legal class, one M4x40 screw and one small washer, '
                   'all specimens shared by both splits, no independent specimen identity or caliper truth.',
            development_sha256=sha(out/'development.json'), fit_inputs=[], T1='NOT_FIT',T2='NOT_FIT',T3='NOT_FIT'))
        return
    decision_file=load(receipt)
    assert decision_file['development_sha256']==sha(out/'development.json') and not decision_file['fit_inputs']
    recall=load(out/'retained_scene_validation.json')
    summary=measure_summary(out,dev+recall)
    summary['val80']=val_confirmation(out)
    save(out/'summary.json',summary)


if __name__=='__main__':
    main()
