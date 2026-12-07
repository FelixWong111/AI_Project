"""Nested specimen/scene validation, full factorial and frozen rule replay."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import csv
from itertools import combinations
import os
from pathlib import Path

import numpy as np

from extract import CONF,HERE,ROOT,DATA,SOURCES,load,save,sha
from geometry import METHODS,entry
from src.models.baseline3.size_repaired import assess

MODS=('W1','W2','S1','S2')
DESIGNS=[c for n in range(5) for c in combinations(MODS,n)]
PREVIOUS=ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'


def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def nominal(row,mod,settings):
    return settings['nominal_mm'].get(row['cid'],{}).get(settings['dimensions'][mod])


def raw_option(r,mod,name):
    if name=='C0':
        return r['c0'][mod]
    return r['candidates'][mod].get(name,entry(status='UNMEASURABLE',reason=r['c0'][mod]['reason']))


def estimated(row,mod,method,train,settings):
    offset=mod.startswith('W') and (method.startswith(mod+'-D-') or method==mod+'-B')
    base='C0' if offset and method.endswith('-B') else method.replace('-D-','-C-') if offset else method
    raw=raw_option(row,mod,base)
    if not offset or raw['status']!='MEASURED':
        return raw
    groups=defaultdict(list)
    for r in train:
        n=nominal(r,mod,settings)
        if mod not in r['c0'] or n is None:
            continue
        value=raw_option(r,mod,base)
        if value['status']=='MEASURED':
            groups[r['specimen']].append(n-value['value'])
    if not groups:
        return entry(status='NOT_FIT',reason='NO_LEGAL_TRAINING_SPECIMEN')
    b=float(np.median([np.median(v) for v in groups.values()]))
    return dict(entry(raw['value']+b),offset_mm=b,offset_fit_specimens=sorted(groups))


def group_key(r,fold):
    return r['specimen'] if fold=='leave_specimen_out' else r['scene']


def select(train,mod,fold,settings):
    """Method selection sees no outer target. A failed inner prediction cannot win."""
    legal=[r for r in train if mod in r['c0'] and nominal(r,mod,settings) is not None
           and r['c0'][mod]['status']=='MEASURED']
    if len({group_key(r,fold) for r in legal})<2:
        return 'C0','INSUFFICIENT_INNER_TRAIN_GROUPS'
    scores={}
    for name in METHODS[mod]:
        groups=defaultdict(list)
        for r in legal:
            inner=[a for a in legal if group_key(a,fold)!=group_key(r,fold)]
            p=estimated(r,mod,name,inner,settings)
            if p['status']!='MEASURED':
                break
            n=nominal(r,mod,settings)
            groups[r['specimen']].append(abs(p['value']-n)/n)
        else:
            scores[name]=np.mean([np.mean(i) for i in groups.values()])
    winner=min(scores,key=scores.get)
    # Prefer the existing output on exact or numerical ties.
    if scores['C0']-scores[winner]<1e-9:
        return 'C0','NO_INNER_IMPROVEMENT'
    return winner,'INNER_COMPLETE_COVERAGE'


def line(r,mod,method,v,fold,settings,code=None,note=None):
    truth=nominal(r,mod,settings)
    p=r['polygon'].get(settings['dimensions'][mod])
    b=r['c0'][mod]['value']
    sc=v['status']=='MEASURED'
    e=lambda a:a is not None and sc
    return dict(fold=fold,design=code,instance=r['instance'],image=r['image'],specimen=r['specimen'],
        cid=r['cid'],dimension=settings['dimensions'][mod],module=mod,method=method,selection=note,
        measurement=v['value'],status=v['status'],reason=v['reason'],
        offset_mm=v.get('offset_mm'),offset_fit_specimens='|'.join(v.get('offset_fit_specimens',[])),
        nominal_reference=truth,polygon_reference=p,
        nominal_error=v['value']-truth if e(truth) else None,
        polygon_error=v['value']-p if e(p) else None,
        paired_c0_nominal_error=b-truth if e(truth) and b is not None else None,
        paired_c0_polygon_error=b-p if e(p) and b is not None else None,
        mask_iou=r['mask_metrics'].get(mod,{}).get('iou'),
        mask_boundary_f1=r['mask_metrics'].get(mod,{}).get('boundary_f1'),mask_sha256=r['mask_sha256'])


def evaluation(rows,settings):
    individual=[]
    combinations_out=[]
    scopes={}
    for fold in settings['folds']:
        for r in rows:
            key=group_key(r,fold)
            train=[a for a in rows if group_key(a,fold)!=key]
            picks={}
            for mod in r['c0']:
                for m in METHODS[mod]:
                    individual.append(line(r,mod,m,estimated(r,mod,m,train,settings),fold,settings))
                token=(fold,key,mod)
                if token not in scopes:
                    scopes[token]=select(train,mod,fold,settings)
                m,status=scopes[token]
                picks[mod]=(m,status,estimated(r,mod,m,train,settings))
            for i,design in enumerate(DESIGNS):
                for mod in MODS:
                    if mod not in picks:
                        m,v,note='NOT_APPLICABLE',entry(status='NOT_APPLICABLE'),None
                        combinations_out.append(dict(fold=fold,design=f'C{i}',instance=r['instance'],
                            image=r['image'],specimen=r['specimen'],cid=r['cid'],module=mod,
                            dimension=settings['dimensions'][mod],method=m,status=v['status']))
                        continue
                    m,note,v=picks[mod] if mod in design else ('C0','MODULE_OFF',r['c0'][mod])
                    combinations_out.append(line(r,mod,m,v,fold,settings,f'C{i}',note))
    selected=[dict(fold=f,holdout=g,module=m,method=v[0],reason=v[1]) for (f,g,m),v in scopes.items()]
    return individual,combinations_out,selected


def metrics(rows):
    result=dict(attempts=len(rows),valid=sum(r['status']=='MEASURED' for r in rows),
                pose_not_estimable=sum(r['status']=='NOT_ESTIMABLE' for r in rows),
                unfit=sum(r['status']=='NOT_FIT' for r in rows))
    result['failed']=result['attempts']-result['valid']
    result['coverage']=result['valid']/len(rows)
    for key in ('nominal','polygon'):
        a=np.asarray([r[key+'_error'] for r in rows if r.get(key+'_error') is not None],float)
        base=[r['paired_c0_'+key+'_error'] for r in rows if r.get('paired_c0_'+key+'_error') is not None]
        result.update({key+'_'+k:v for k,v in dict(
            n=len(a),paired_c0_n=len(base),paired_c0_mae=float(np.mean(np.abs(base))) if base else None,
            mae=float(np.mean(np.abs(a))) if len(a) else None,median_ae=float(np.median(np.abs(a))) if len(a) else None,
            bias=float(np.mean(a)) if len(a) else None,sd=float(np.std(a,ddof=1)) if len(a)>1 else None,
            rmse=float(np.sqrt(np.mean(a*a))) if len(a) else None,max_ae=float(np.max(np.abs(a))) if len(a) else None,
            p95_abs=float(np.percentile(np.abs(a),95)) if len(a) else None).items()})
    return result


def summaries(rows,fields,by_class=True):
    groups=defaultdict(list)
    for r in rows:
        if r['status']=='NOT_APPLICABLE':
            continue
        groups[tuple(r[f] for f in fields)+('ALL',)].append(r)
        if by_class:
            groups[tuple(r[f] for f in fields)+(r['cid'],)].append(r)
    return [dict(zip((*fields,'class_id'),k),**metrics(v)) for k,v in groups.items()]


def combined_rank(rows):
    # Common target population across all 16 designs for each fold and dimension.
    groups=defaultdict(dict)
    for r in rows:
        if r.get('nominal_reference') is not None:
            groups[(r['fold'],r['dimension'],r['instance'])][r['design']]=r
    valid={k for k,v in groups.items() if len(v)==16 and all(r.get('nominal_error') is not None for r in v.values())}
    by_design=defaultdict(list)
    for key,block in groups.items():
        if key in valid:
            for name,r in block.items():
                by_design[(key[0],name,key[1])].append(abs(r['nominal_error'])/r['nominal_reference'])
    result=[]
    for f in sorted({k[0] for k in groups}):
        for i,design in enumerate(DESIGNS):
            name='C'+str(i)
            dd={k[2]:float(np.mean(v)) for k,v in by_design.items() if k[:2]==(f,name)}
            selected=[r for r in rows if r['fold']==f and r['design']==name and r['status']!='NOT_APPLICABLE']
            result.append(dict(fold=f,design=name,enabled='+'.join(design) or 'C0',
                valid=sum(r['status']=='MEASURED' for r in selected),opportunities=len(selected),
                common_legal_dimension_targets=sum(k[0]==f for k in valid),
                dimension_equal_mean_relative_ae=float(np.mean(list(dd.values()))) if len(dd)==4 else None,**dd))
    return result


def local_challenges(rows,records,settings):
    bands=load(ROOT/'models/release/baseline3/selection.json')['bands']
    specs={str(r['class_id']):r for r in load(ROOT/'config/p06_part_specs_candidate.json')['items']}
    source={r['image']:r for r in records}
    groups=defaultdict(list)
    for r in rows:
        if r['status']!='NOT_APPLICABLE':
            groups[(r['fold'],r['design'],r['image'])].append(r)
    result=[]
    for (fold,design,image),rs in groups.items():
        ref=source[image]; cid=ref['cid']
        target=[cid] if cid!='0' else ['5'] if 'W1' in ref['c0'] else ['1','2','3']
        check=[]
        for c in target:
            status=all(r['status']=='MEASURED' for r in rs)
            measurement=dict(status='MEASURED_CANDIDATE' if status else 'UNMEASURABLE',
                dimensions={r['dimension']:{'mm_estimate':r['measurement']} for r in rs if r['status']=='MEASURED'},
                diagnostics=deepcopy(ref['quality']))
            outcome,dims,intervals=assess(measurement,int(c),bands,specs[c])
            check.append(dict(class_id=c,rule=outcome,dimensions=dims,intervals=intervals))
        verdict='ACCEPT' if any(r['rule']=='WITHIN_DEVELOPMENT_BAND' for r in check) else (
            'REJECT' if all(r['rule']=='OUTSIDE_DEVELOPMENT_BAND' for r in check) else 'REVIEW')
        result.append(dict(fold=fold,design=design,image=image,specimen=ref['specimen'],truth_class=cid,verdict=verdict,
                           original_measurement={r['dimension']:ref['c0'][r['module']]['value'] for r in rs},
                           optimized={r['dimension']:r['measurement'] for r in rs},
                           methods={r['dimension']:r['method'] for r in rs},
                           rule_details=check,scope='PART_SIZE_ONLY_NOT_PRODUCTION'))
    return result


def val_gate(out):
    e0=load(PREVIOUS/'summary.json')['modes']['E0']['metrics']
    e2={x['image_id']:x['events'] for x in load(PREVIOUS/'E2/predictions/replacement_trace.json')}
    status=[x for x in load(PREVIOUS/'E0/predictions/diagnostics.json')['images']]
    rows=[]
    cases=[]
    for mode,design in enumerate(DESIGNS):
        cm=e0['confusion_matrix']; s=e0['status_counts']
        rows.append(dict(design='C'+str(mode),modules='+'.join(design) or 'C0',n=80,
            promoted=0,accuracy=e0['all_input_correct_fraction'],False_PASS=cm['fn'],False_FAIL=cm['fp'],
            review=s['REVIEW'],Correct_PASS=cm['tn'],Correct_FAIL=cm['tp'],PASS_Rate=s['PASS']/80,
            scope='NO_ELIGIBLE_AUXILIARY_PROMOTION'))
        for item in status:
            x=item['result']; name=item['image_id']
            if x['status']=='REVIEW':
                cases.append(dict(design='C'+str(mode),image=name,original_status=x['status'],final_status=x['status'],
                    freeze_rule=x['inspection']['decision_review_reasons'],
                    original_unet_evidence=[dict(id=a['detection_id'],size=a['size'],
                        dimensions=a.get('proposed_measurement',{}).get('dimensions',{}) if a.get('proposed_measurement') else {})
                        for a in e2[name]],
                    optimized_evidence='NOT_RUN_NO_INDEPENDENT_PAIRED_REFERENCE',
                    change_reason='GATE_CLOSED'))
    table(out/'system_comparison.csv',rows)
    save(out/'val80_review_trace.json',cases)


def render(out,individual,rank):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    dest=out/'plots';dest.mkdir()
    for m in MODS:
        scope=dest/m;scope.mkdir()
        names=[];values=[]
        for method in METHODS[m]:
            err=[r['nominal_error'] for r in individual if r['fold']=='leave_scene_out' and r['module']==m
                 and r['method']==method and r['nominal_error'] is not None]
            if err:
                names.append(method);values.append(err)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        axes[0].boxplot(values,tick_labels=names)
        axes[0].tick_params(axis='x',rotation=30)
        axes[0].axhline(0,color='gray')
        for nm,v in zip(names,values):
            axes[1].hist(v,bins=7,histtype='step',label=nm)
        axes[1].legend(fontsize=7)
        for ax in axes: ax.set_ylabel('Signed error (projected mm)' if ax==axes[0] else 'Views')
        fig.savefig(scope/'nominal_errors.png',dpi=130)
        plt.close(fig)
    data=[r for r in rank if r['fold']=='leave_scene_out']
    dims=['outer_diameter','inner_diameter','underhead_length','thread_major_diameter']
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
    image=ax.imshow(np.array([[r.get(k,np.nan)*100 for k in dims] for r in data]),aspect='auto',cmap='viridis')
    ax.set_xticks(range(4),dims,rotation=20)
    ax.set_yticks(range(len(data)),[r['design']+' '+r['enabled'] for r in data])
    fig.colorbar(image,ax=ax,label='Common-target normalized MAE (%)')
    fig.savefig(dest/'combination_heatmap.png',dpi=130)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for f in sorted({r['fold'] for r in rank}):
        a=[r for r in rank if r['fold']==f]
        ax.plot([r['design'] for r in a],[100*r['dimension_equal_mean_relative_ae'] if r['dimension_equal_mean_relative_ae'] is not None else np.nan for r in a],
                marker='o',label=f)
    ax.legend()
    ax.set_ylabel('Four-dimension mean relative absolute error (%)')
    fig.savefig(dest/'overall_comparison.png',dpi=130)
    plt.close(fig)


def run(out):
    rows=load(out/'measurements_cache.json'); settings=load(CONF)
    provenance=load(out/'provenance.json')
    assert sha(CONF)==provenance['config_sha256']
    assert sha(SOURCES)==provenance['source_cache_sha256']
    assert all(sha(ROOT/k)==h for k,h in provenance['protected'].items())
    dest=out/'results';dest.mkdir(exist_ok=False)
    individual,combo,chosen=evaluation(rows,settings)
    a=summaries(individual,('fold','module','method','dimension'))
    b=summaries(combo,('fold','design','dimension'))
    rank=combined_rank(combo)
    table(dest/'individual_comparison.csv',a)
    table(dest/'measurement_errors.csv',individual)
    table(dest/'combination_measurements.csv',combo)
    table(dest/'combination_comparison.csv',b)
    table(dest/'pairwise_comparison.csv',[x for x in b if 5<=int(x['design'][1:])<=10])
    table(dest/'specimen_grouped_results.csv',summaries(combo,('fold','design','specimen','dimension'),False))
    table(dest/'fold_selections.csv',chosen)
    table(dest/'combination_ranking.csv',rank)
    cases=local_challenges(combo,rows,settings)
    save(dest/'size_rule_trace.json',cases)
    groups=defaultdict(Counter)
    for r in cases:
        groups[(r['fold'],r['design'],'ID0' if r['truth_class']=='0' else 'LEGAL')][r['verdict']]+=1
    table(dest/'size_rule_counts.csv',[dict(fold=f,design=d,group=g,accept=v['ACCEPT'],reject=v['REJECT'],review=v['REVIEW'])
                                    for (f,d,g),v in groups.items()])
    retained=load(SOURCES.with_name('retained_scene_validation.json'))
    valid_images={r['image_id'] for r in load(DATA/'accepted/instances.json')}
    assert not valid_images&{r['image_id'] for r in retained}
    val_gate(dest)
    save(dest/'verification.json',dict(frozen_assets_match=True,run_cohort=len(rows),
        retained_count=len(retained),retained_eligible=0,
        retained_shared_specimens=sorted({r['specimen'] for r in rows}&{r['specimen'] for r in retained}),
        matrix_designs=16,stage3_reserved='NOT_ACCESSED'))
    render(out,individual,rank)
    print(f'{len(individual)} individual rows, {len(combo)} combination rows, {len(cases)} size decisions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    run(HERE/'runs'/a.run_id)
