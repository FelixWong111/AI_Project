"""Evaluate calibration on the polygon-backed study population only."""
import argparse
from copy import deepcopy
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from scripts.stage3.oracle_contours import measure
from src.models.baseline3.size_repaired import assess

HERE = Path(__file__).resolve().parent
NOM = ROOT/'outputs/stage3/unet/nominal_spec_validation/nominal-20261206'
INTERVAL = ROOT/'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z'
DATA = ROOT/'data/stage3/unet/dataset_v002'
PREV = ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
L,D,O,I = 'underhead_length','thread_major_diameter','outer_diameter','inner_diameter'
METHODS = ('C0','C1','C2','C3','C4')
LABEL = dict(zip(('01','02','03','05','06','07'),('3','1','0','0','2','5')))


def table(out,name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    write_csv(out/(name+'.csv'),[{k:r.get(k) for k in fields} for r in rows])


def cohort():
    frozen=load(NOM/'provenance.json')
    scale=frozen['scale_px_per_mm']
    raw={r['image_id']:r for r in load(INTERVAL/'development.json')}
    exif={r['image_id']:r for r in load(ROOT/'results/baseline3_v2_experiment/size_development_v1/capture_exif_audit.json')}
    refs=load(NOM/'specifications.json')
    records=[]
    for x in load(DATA/'accepted/instances.json'):
        specimen=x['physical_object_id']
        if specimen=='UNKNOWN':
            continue
        y=raw[x['image_id']]
        assert (y['specimen'],y['truth_id'],y['image_path'])==(specimen,x['class_id'],x['original_image_path'])
        class_id=LABEL[specimen[-2:]]
        washer=x['family'].endswith('washer')
        labels=('washer_outer','washer_inner') if washer else ('screw_outer','screw_shaft')
        assert set(x['polygons'])==set(labels)
        try:
            oracle,_=measure(*(np.array(x['polygons'][k]) for k in labels),scale,washer,{})
        except ValueError as exc:
            oracle=dict(status='UNMEASURABLE',dimensions={},reason=str(exc))
        m=y['methods']['unet']
        box=y['box']
        nominal=refs.get('ID'+class_id,{}).get('reference_mm',{})
        for dimension in ((O,I) if washer else (L,D)):
            md=m['dimensions'].get(dimension,{}); od=oracle['dimensions'].get(dimension,{})
            val=md.get('mm_estimate') if m['status']=='MEASURED_CANDIDATE' else None
            ref=od.get('mm_estimate') if oracle['status']=='MEASURED_CANDIDATE' else None
            n=nominal.get(dimension)
            row=dict(image=x['image_id'],instance=x['instance_id'],scene=x['scene_group'],specimen=specimen,
                class_id=class_id,dimension=dimension,n=n,pred=val,polygon=ref,
                total_error=val-n if val is not None and n is not None else None,
                contour_component=val-ref if val is not None and ref is not None else None,
                reference_component=ref-n if ref is not None and n is not None else None,
                roi_long_side=max(box[2]-box[0],box[3]-box[1]) if box else None,
                angle_deg=None,zoom=exif.get(x['image_id'],{}).get('digital_zoom'),
                lighting='UNRECORDED',status=m['status'],reason=m['reason'],roi_route=y['roi_route'],
                polygon_status=oracle['status'],polygon_reason=oracle.get('reason'))
            line=oracle['dimensions'].get(L,{}).get('line_xy')
            if line:
                dx,dy=np.subtract(*line)
                angle=abs(float(np.degrees(np.arctan2(dy,dx))))%180
                row['angle_deg']=min(angle,180-angle)
            records.append(row)
    return records,raw


def fit(data, method, dimension, cid, target='n'):
    if method=='C0':
        return (1.,0.)
    rows=[r for r in data if r['dimension']==dimension and r[target] is not None and r['pred'] is not None
          and r['class_id']!='0' and (method!='C2' or r['class_id']==cid)]
    groups=defaultdict(list)
    for r in rows:
        groups[r['specimen']].append((r['pred'],r[target]))
    if not groups:
        return None
    x,y=np.array([np.median(g,axis=0) for g in groups.values()]).T
    if method in ('C1','C2'):
        return 1.,float(np.median(y-x))
    if method=='C3':
        if len(x)<2 or np.ptp(y)<1e-6 or np.ptp(x)<1e-6:
            return None
        a,b=np.polyfit(x,y,1)
        return (float(a),float(b)) if a>0 else None
    return float(np.median(y/x)),0.


def eval_calibration(rows):
    detailed=[]
    for split in ('leave_scene_out','leave_specimen_out'):
        group='scene' if split=='leave_scene_out' else 'specimen'
        for r in rows:
            if r['class_id']=='0' or r['n'] is None:
                continue
            train=[x for x in rows if x[group]!=r[group]]
            for method in METHODS:
                coeff=fit(train,method,r['dimension'],r['class_id'])
                v=coeff[0]*r['pred']+coeff[1] if coeff and r['pred'] is not None else None
                detailed.append(dict(fold=split,method=method,instance=r['instance'],specimen=r['specimen'],
                    class_id=r['class_id'],dimension=r['dimension'],corrected=v,error=v-r['n'] if v is not None else None,
                    a=coeff[0] if coeff else None,b=coeff[1] if coeff else None))
    summary=[]
    for k in sorted({(r['fold'],r['dimension'],r['method']) for r in detailed}):
        group=[r for r in detailed if (r['fold'],r['dimension'],r['method'])==k]
        errs=[r['error'] for r in group if r['error'] is not None]
        common={r['instance'] for r in group if r['error'] is not None}
        base=[r['error'] for r in detailed if r['fold']==k[0] and r['dimension']==k[1] and
              r['method']=='C0' and r['instance'] in common]
        summary.append(dict(fold=k[0],dimension=k[1],method=k[2],targets=len(group),scored=len(errs),
            bias=float(np.mean(errs)) if errs else None,mae=float(np.mean(np.abs(errs))) if errs else None,
            common_C0_mae=float(np.mean(np.abs(base))) if base else None))
    return detailed,summary


def interval_challenge(rows,raw,mults):
    bands=load(ROOT/'models/release/baseline3/selection.json')['bands']
    specs={str(r['class_id']):r for r in load(ROOT/'config/p06_part_specs_candidate.json')['items']}
    groups=defaultdict(list)
    for r in rows:
        groups[r['image']].append(r)
    definitions=[]; attempts=[]
    for method in METHODS:
        for mult in ([None] if method=='C0' else mults):
            for cid in ('1','2','3','5'):
                for dim,band in bands[cid].items():
                    center=specs[cid]['dimensions'][dim]['reference_mm']
                    half=(band['max_mm']-band['min_mm'])/2
                    definitions.append(dict(method=method,hypothesis=mult,cid=cid,dimension=dim,
                        low=band['min_mm'] if mult is None else center-mult*half,
                        high=band['max_mm'] if mult is None else center+mult*half,
                        scope='FROZEN' if mult is None else 'SENSITIVITY_NOT_MANUFACTURING_TOLERANCE'))
            for image,g in groups.items():
                r=g[0]; cid=r['class_id']
                targets=[cid] if cid!='0' else ['5'] if r['dimension'] in (O,I) else ['1','2','3']
                verdicts=[]
                for label in targets:
                    m=deepcopy(raw[image]['methods']['unet'])
                    m['diagnostics']=m.pop('quality')
                    target_bands={label:{}}
                    for f in g:
                        dim=f['dimension']
                        b=next(x for x in reversed(definitions) if x['cid']==label and x['dimension']==dim)
                        target_bands[label][dim]={'min_mm':b['low'],'max_mm':b['high']}
                        coeff=fit([x for x in rows if x['scene']!=r['scene']],method,dim,label)
                        if not coeff:
                            m['status']='UNMEASURABLE'
                        elif dim in m['dimensions']:
                            v=m['dimensions'][dim]
                            v['mm_estimate']=coeff[0]*v['mm_estimate']+coeff[1]
                    if method not in ('C0','C1','C2') and m['status']=='MEASURED_CANDIDATE':
                        # Transform the local repeatability interval if its dimension slope changes.
                        slopes=[fit([x for x in rows if x['scene']!=r['scene']],method,f['dimension'],label)[0] for f in g]
                        m['diagnostics']['measurement_uncertainty_mm']*=max(slopes)
                    verdicts.append(assess(m,int(label),target_bands,specs[label])[0])
                state='ACCEPT' if 'WITHIN_DEVELOPMENT_BAND' in verdicts else (
                    'REJECT' if all(v=='OUTSIDE_DEVELOPMENT_BAND' for v in verdicts) else 'REVIEW')
                attempts.append(dict(method=method,hypothesis=mult,image=image,specimen=r['specimen'],cid=cid,
                    conclusion=state,details='|'.join(verdicts),scope='SAME_SPECIMEN_DEVELOPMENT_CROSS_SCENE'))
    return definitions,attempts


def plots(out,rows,details,definitions):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    dest=out/'plots'; dest.mkdir()
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for d,ax in zip((L,D,O,I),axes.flat):
        for key in ('total_error','contour_component','reference_component'):
            values=[r[key] for r in rows if r['dimension']==d and r['n'] is not None and r[key] is not None]
            ax.hist(values,bins=9,histtype='step',label=key)
        ax.set(title=d,xlabel='Signed difference (projected mm)')
        ax.legend(fontsize=7)
    fig.savefig(dest/'error_histograms.png',dpi=130)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for d,ax in zip((L,D,O,I),axes.flat):
        groups=[[r['error'] for r in details if r['dimension']==d and r['method']==m and
                 r['fold']=='leave_scene_out' and r['error'] is not None] for m in METHODS]
        ax.boxplot(groups,tick_labels=METHODS)
        ax.axhline(0,color='gray')
        ax.set(title=d,ylabel='Signed difference (projected mm)')
    fig.savefig(dest/'calibration_boxplots.png',dpi=130)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for d,ax in zip((L,D,O,I),axes.flat):
        rr=[r for r in rows if r['dimension']==d and r['pred'] is not None]
        for cid in sorted({r['class_id'] for r in rr}):
            values=[r['pred'] for r in rr if r['class_id']==cid]
            ax.scatter(values,[float(cid)]*len(values),label=f'ID{cid}')
            for b in definitions:
                if b['method']=='C1' and b['hypothesis']==1. and b['cid']==cid and b['dimension']==d:
                    ax.axvspan(b['low'],b['high'],alpha=.14)
        c=fit(rows,'C3',d,'1')
        if c and rr:
            ia=np.linspace(min(r['pred'] for r in rr if r['class_id']!='0'),max(r['pred'] for r in rr if r['class_id']!='0'),20)
            second=ax.twinx()
            second.plot(ia,c[0]*ia+c[1],'k--',label='C3 development fit')
            second.set_ylabel('C3 estimate')
        ax.set(title=d,xlabel='Raw measurement (projected mm)',ylabel='Class ID')
    fig.savefig(dest/'intervals_and_fit.png',dpi=130)
    plt.close(fig)


def repeatability(rows):
    output=[]
    for spec,dim in sorted({(r['specimen'],r['dimension']) for r in rows}):
        scope=[r for r in rows if r['specimen']==spec and r['dimension']==dim and r['pred'] is not None]
        if not scope:
            continue
        median_roi=np.median([r['roi_long_side'] for r in scope])
        cohorts={'all':scope}
        for r in scope:
            a=r['angle_deg']
            angle='unrecorded' if a is None else 'horizontal' if a<=30 else 'vertical' if a>=60 else 'oblique'
            size='small_roi' if r['roi_long_side']<=median_roi else 'large_roi'
            for key in ('angle/'+angle,'roi/'+size,'lighting/unrecorded'):
                cohorts.setdefault(key,[]).append(r)
        for key,g in cohorts.items():
            x=[r['pred'] for r in g]; errors=[r['total_error'] for r in g if r['total_error'] is not None]
            output.append(dict(specimen=spec,dimension=dim,view_group=key,n=len(x),
                mean_mm=float(np.mean(x)),sd_mm=float(np.std(x,ddof=1)) if len(x)>1 else None,
                nominal_bias=float(np.mean(errors)) if errors else None))
    return output


def main(out):
    import shutil
    out.mkdir(parents=True,exist_ok=False)
    cfg=load(HERE/'config.json'); rows,raw=cohort()
    table(out,'measurement_error',rows)
    table(out,'repeatability',repeatability(rows))
    breakdown=[]
    for c,d in sorted({(r['class_id'],r['dimension']) for r in rows}):
        a=[r for r in rows if (r['class_id'],r['dimension'])==(c,d)]
        b=dict(class_id=c,dimension=d,n=len(a),specimens=len({r['specimen'] for r in a}))
        for k in ('total_error','contour_component','reference_component'):
            v=[r[k] for r in a if r[k] is not None]
            b[k+'_n']=len(v)
            b[k+'_mean']=float(np.mean(v)) if v else None
            b[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        breakdown.append(b)
    table(out,'bias_summary',breakdown)
    details,summary=eval_calibration(rows)
    table(out,'calibration_folds',details);table(out,'calibration_comparison',summary)
    defs,decisions=interval_challenge(rows,raw,cfg['halfwidth_multipliers'])
    table(out,'interval_candidates',defs);table(out,'interval_outcomes',decisions)
    plots(out,rows,details,defs)
    overlays=out/'overlays';overlays.mkdir()
    for p in (NOM/'overlays').glob('*.png'):
        shutil.copyfile(p,overlays/p.name)
    save(out/'freeze.json',dict(status='NOT_FIT_FOR_DEPLOYMENT',fit_image_ids=sorted({r['image'] for r in rows}),
         config_sha256=sha(HERE/'config.json'),weights_sha256=load(NOM/'provenance.json')['checkpoint_sha256']['123'],
         fit_source_sha256=sha(INTERVAL/'development.json'),polygon_manifest_sha256=sha(DATA/'accepted/instances.json'),
         descriptive_full_development_coefficients=[dict(method=m,cid=c,dimension=d,coeff=fit(rows,m,d,c))
             for m in METHODS for c in ('1','2','3','5') for d in ((O,I) if c=='5' else (L,D))]))
    # Held-out measurement and production review evidence are inspected only after freezing.
    fit_ids={r['image'] for r in rows}
    retained=load(INTERVAL/'retained_scene_validation.json')
    assert fit_ids.isdisjoint({r['image_id'] for r in retained})
    assert {r['image_id'] for r in load(DATA/'accepted/instances.json')}.isdisjoint({r['image_id'] for r in retained})
    baseline=load(PREV/'summary.json')['modes']['E0']['metrics']
    v={x['image_id']:x['result'] for x in load(PREV/'E0/predictions/diagnostics.json')['images']}
    review={n:r['inspection']['decision_review_reasons'] for n,r in v.items() if r['status']=='REVIEW'}
    assert fit_ids.isdisjoint(v)
    stats=baseline['confusion_matrix']; states=baseline['status_counts']
    # Both required independent gates remain closed on this cohort. No production decision is replayed with inferred identities.
    system=[dict(scheme=m,images=80,eligible_review=0,status='OBSERVED' if m=='v2' else 'GATED_NO_PAIRED_SPECIMEN_EVIDENCE',
        accuracy=baseline['all_input_correct_fraction'],false_pass=stats['fn'],false_fail=stats['fp'],
        review=states['REVIEW'],correct_pass=stats['tn'],correct_fail=stats['tp'],
        pass_rate=states['PASS']/80,coverage=baseline['prediction_coverage']) for m in ('v2','C0辅助','校准辅助','专用区间辅助')]
    table(out,'system_comparison',system)
    save(out/'validation_scope.json',dict(retained_views=len(retained),retained_eligible_paired_polygon=0,
         retained_shared_fit_specimens=sorted({r['specimen'] for r in rows}&{r['specimen'] for r in retained}),
         val80_size_recovery_eligible=0,val80_review=review,stage3_reserved='NOT_ACCESSED'))
    print(Counter((r['class_id'],r['specimen']) for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    main(HERE/a.run_id)
