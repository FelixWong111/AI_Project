"""Fit and freeze on development, then replay the original held scenes exactly once."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from audit_washer_data import (CACHE, GEO, HERE, PROTOCOL, ROOT, SELECTION, load, protected,
                               read_csv, save, sha, table)
from decision_policies import DIMENSIONS, POLICIES, decide, fit_offsets, fit_rules, measure, old_decision

CONFIG = load(PROTOCOL)
SPECS = next(x for x in load(ROOT/'config/p06_part_specs_candidate.json')['items'] if x['class_id']==5)
BANDS = load(SELECTION)['bands']
RESULTS = HERE/'results'
BASELINE = ('E0','E1')


def extract(row, measurement):
    measurement_ok = (measurement['status']=='MEASURED_CANDIDATE' and
                      measurement['quality'].get('quality_valid_for_rejection', False))
    row = dict(row, measurement_quality='MEASURED_CANDIDATE' if measurement_ok else 'UNMEASURABLE',
               measurement_reason=measurement['reason'] or ('' if measurement_ok else 'QUALITY_GATE'),
               C0_outer=None,C0_inner=None,C5_raw_outer=None,
               outer_ellipse_rms_fraction=None,inner_ellipse_rms_fraction=None,
               local_uncertainty_mm=None,outer_axis_ratio=None,inner_axis_ratio=None)
    if measurement_ok:
        q = measurement['quality']
        outer,inner = (measurement['dimensions'][d]['mm_estimate'] for d in DIMENSIONS)
        assert np.allclose([outer,inner], [max(q[k]['axes_mm']) for k in ('outer','inner')])
        assert all(np.isfinite(v) and v>0 for v in (outer,inner,*q['outer']['axes_mm']))
        row.update(C0_outer=outer,C0_inner=inner,C5_raw_outer=min(q['outer']['axes_mm']),
                   outer_ellipse_rms_fraction=q['outer_ellipse_rms_fraction'],
                   inner_ellipse_rms_fraction=q['inner_ellipse_rms_fraction'],
                   outer_axis_ratio=q['outer']['axis_ratio'],inner_axis_ratio=q['inner']['axis_ratio'],
                   local_uncertainty_mm=q['measurement_uncertainty_mm'])
    return row


def rows_for(out, section):
    dev = section == 'development'
    audit = read_csv(out/'scene_audit.csv')
    saved = {m['image_id']:m for m in load(CACHE/('development.json' if dev else 'retained_scene_validation.json'))}
    geo = {p['image']:p for p in load(GEO/'measurements_cache.json') if 'W1' in p['c0']} if dev else {}
    output = []
    with np.load(GEO/'frozen_masks.npz',allow_pickle=False) as masks:
        for row in audit:
            if (row['source_split']=='development') != dev:
                continue
            m = saved[row['image_id']]
            assert (m['image_path'],m['scene_id'],m['specimen'],str(m['truth_id']),m['family']) == (
                row['image_path'],row['scene_id'],row['specimen_id'],row['truth_id'],5)
            p = geo.get(row['image_id'])
            current = extract(row,m['methods']['unet'])
            if p:
                if p['mask_sha256']:
                    packed = masks[Path(p['image']).stem+'_packbits']
                    assert hashlib.sha256(packed.tobytes()).hexdigest()==p['mask_sha256']
                comparable = [current['C0_outer'],current['C0_inner'],current['C5_raw_outer']]
                frozen = [p['c0']['W1']['value'],p['c0']['W2']['value'],
                          p['candidates']['W1'].get('W1-C-minor',{}).get('value')]
                assert (np.allclose(comparable,frozen,atol=0.0001) if all(v is not None for v in comparable)
                        else comparable == frozen == [None,None,None])
            output.append(current | dict(
                raw_class_id=m['raw_class_id'],roi_route=m['roi_route'],
                mask_sha256=p['mask_sha256'] if p else None,
                prediction_cache='SINGLE_SHARED_UNET_MEASUREMENT_CACHE',
                box=m['box'],frozen_yolo=m['raw_objects']))
    return output


def classify(row, model, policy, params):
    vals = measure(row,params['offsets'] if model=='C5' else None)
    status, reason, trace = (old_decision(row,vals,BANDS,SPECS) if policy=='original'
                             else decide(policy,row,vals,params['rules'][model]))
    return dict(image_id=row['image_id'],scene_component=row['scene_component'],truth_id=row['truth_id'],
                partition=row['partition'],specimen_id=row['specimen_id'],roi_route=row['roi_route'],
                measurement_quality=row['measurement_quality'],method=model,policy=policy,
                pred=status,reason=reason,outer_mm=None if vals is None else float(vals[0]),
                inner_mm=None if vals is None else float(vals[1]),trace=trace)


def predict(rows, params):
    return [classify(row,model,policy,params) for row in rows for model in ('C0','C5')
            for policy in ('original',*POLICIES)]


def summaries(trace):
    results = []
    for scope in ('ALL_ROI_ROUTES','FROZEN_YOLO_ONLY','COMMON_MEASURABLE'):
        comparable = [r for r in trace if scope=='ALL_ROI_ROUTES' or
                      (scope=='FROZEN_YOLO_ONLY' and r['roi_route']=='FROZEN_YOLO') or
                      (scope=='COMMON_MEASURABLE' and r['measurement_quality']=='MEASURED_CANDIDATE')]
        for model in ('C0','C5'):
            for policy in ('original',*POLICIES):
                rows = [r for r in comparable if (r['method'],r['policy'])==(model,policy)]
                cc = Counter((r['truth_id'],r['pred']) for r in rows)
                by_id = Counter(r['truth_id'] for r in rows)
                a,b,c = (cc['5',k] for k in ('PASS','FAIL','REVIEW'))
                j,k,l = (cc['0',k] for k in ('FAIL','PASS','REVIEW'))
                n = len(rows)
                results.append(dict(scope=scope,method=model,policy=policy,n=n,
                    components=len({r['scene_component'] for r in rows}),
                    ID5_n=by_id['5'],ID0_n=by_id['0'],ID5_PASS=a,ID5_False_FAIL=b,ID5_REVIEW=c,
                    ID0_FAIL=j,ID0_False_PASS=k,ID0_REVIEW=l,
                    ID5_acceptance=a/by_id['5'] if by_id['5'] else None,
                    ID5_review_rate=c/by_id['5'] if by_id['5'] else None,
                    ID0_rejection=j/by_id['0'] if by_id['0'] else None,REVIEW_rate=(c+l)/n if n else None,
                    coverage=(n-c-l)/n if n else None,
                    measurement_coverage=sum(r['measurement_quality']=='MEASURED_CANDIDATE' for r in rows)/n if n else None))
    return results


def parameters(rows):
    offsets = fit_offsets(rows,CONFIG['nominal_mm']['5'])
    return dict(offsets=offsets,rules={'C0':fit_rules(rows,None),'C5':fit_rules(rows,offsets)})


def flattened(params, fold):
    result = []
    for method in ('C0','C5'):
        for key in ('outer','inner','joint','distance'):
            result.append(dict(fold=fold,method=method,dimension=key,
                               offset_outer_mm=params['offsets'][0] if method=='C5' else 0,
                               offset_inner_mm=params['offsets'][1] if method=='C5' else 0,
                               **params['rules'][method][key]))
    return result


def quality_key(r):
    return (-r['ID0_False_PASS'],r['ID5_PASS'],r['ID0_FAIL'],-r['ID5_False_FAIL'],
            -(r['ID0_REVIEW']+r['ID5_REVIEW']))


def fit(out):
    records = rows_for(out,'development')
    development = [r for r in records if r['partition']=='development']
    trace, folds = [], []
    for group in sorted({r['scene_component'] for r in development}):
        train = [r for r in development if r['scene_component']!=group]
        eval_rows = [r for r in development if r['scene_component']==group]
        params = parameters(train)
        trace.extend(predict(eval_rows,params))
        folds.extend(flattened(params,group))
    stats = summaries(trace)
    table(out/'decision_comparison.csv',stats)
    save(out/'development_predictions.json',trace)
    table(out/'threshold_stability.csv',folds)
    params = parameters(development)
    table(out/'interval_candidates.csv',flattened(params,'FULL_DEVELOPMENT')+[
        dict(fold='FROZEN_BASELINE',method='original',dimension=dim,
             low=BANDS['5'][dim]['min_mm'],high=BANDS['5'][dim]['max_mm']) for dim in DIMENSIONS])
    candidates = [r for r in stats if r['scope']=='ALL_ROI_ROUTES']
    ranking = sorted(candidates,key=quality_key,reverse=True)
    chosen = {m:next(r['policy'] for r in ranking if r['method']==m and r['policy']!='original')
              for m in ('C0','C5')}
    original = next(r for r in candidates if r['method']=='C0' and r['policy']=='original')
    def improves(r):
        return (r['ID0_False_PASS']==0 and r['ID0_FAIL']>=original['ID0_FAIL']
                and r['ID5_PASS']>original['ID5_PASS'])
    benefit = any(improves(r) for r in ranking if r['policy']!='original')
    freeze = dict(status='FITTED_FOR_RESEARCH' if benefit else 'NOT_FIT',
                  rationale='Require strictly more held-in-development ID5 admissions with zero ID0 false passes and no lost ID0 rejections.',
                  offsets=params['offsets'],rules=params['rules'],selected_new=chosen,
                  rank_basis='Development component CV. Order: zero false passes, legal acceptance, ID0 rejection, false fails, reviews. Fixed policy order breaks ties.',
                  ranking=ranking,system_gate='ENABLED_IF_OTHER_GATES_CLEAR' if benefit else 'CLOSED',
                  development_cache_sha256=sha(CACHE/'development.json'),
                  protocol_sha256=sha(PROTOCOL),scene_audit_sha256=sha(out/'scene_audit.csv'))
    assert protected()==load(out/'audit.json')['protected']
    save(out/'freeze.json',freeze)
    print(freeze['status'],chosen,params['offsets'],flush=True)


def describe(rows, offsets):
    stats = []
    for subset in ('development','holdout'):
        for cid in ('5','0'):
            source = [r for r in rows if r['partition']==subset and r['truth_id']==cid]
            for model in ('C0','C5'):
                for i,key in enumerate(DIMENSIONS):
                    values = [v[i] for r in source if (v:=measure(r,offsets if model=='C5' else None)) is not None]
                    scored = [(r,v[i]) for r in source if (v:=measure(r,offsets if model=='C5' else None)) is not None
                              and r['annotation_quality']=='ACCEPTED_POLYGON']
                    stat = dict(partition=subset,truth_id=cid,method=model,dimension=key,eligible=len(source),
                                measured=len(values),coverage=len(values)/len(source),paired=len(scored))
                    if values:
                        stat.update(dict(zip(('min','p05','p25','median','p75','p95','max'),
                                             np.percentile(values,[0,5,25,50,75,95,100]).tolist())),
                                    mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))
                    for ref in ('nominal','polygon'):
                        e = [x-(CONFIG['nominal_mm'][cid][i] if ref=='nominal' else
                                float(r['polygon_'+key.split('_')[0]+'_mm'])) for r,x in scored]
                        if e:
                            stat.update({ref+'_'+k:v for k,v in dict(
                                bias=float(np.mean(e)),MAE=float(np.mean(np.abs(e))),
                                RMSE=float(np.sqrt(np.mean(np.square(e)))),
                                P95_error=float(np.percentile(np.abs(e),95))).items()})
                    stats.append(stat)
    return stats


def group_findings(rows, offsets):
    output = []
    for partition in ('development','holdout'):
        for model in ('C0','C5'):
            by_label={}
            for cid in ('5','0'):
                x = np.array([v for r in rows if r['partition']==partition and r['truth_id']==cid and
                              (v:=measure(r,offsets if model=='C5' else None)) is not None])
                by_label[cid]=x
                output.append(dict(partition=partition,method=model,cid=cid,n=len(x),
                                   pearson_outer_inner=np.corrcoef(x.T)[0,1]))
            for i,d in enumerate(DIMENSIONS):
                legal,wrong=(by_label[c][:,i] for c in ('5','0'))
                output.append(dict(partition=partition,method=model,cid='5-0',dimension=d,
                                   strict_gap=min(legal)-max(wrong),robust_gap=np.percentile(legal,5)-np.percentile(wrong,95)))
    return output


def evaluate(out):
    freeze = load(out/'freeze.json')
    assert freeze['protocol_sha256']==sha(PROTOCOL)
    assert freeze['scene_audit_sha256']==sha(out/'scene_audit.csv')
    assert freeze['development_cache_sha256']==sha(CACHE/'development.json')
    locked = sha(out/'freeze.json')
    rows = rows_for(out,'development')+rows_for(out,'holdout')
    held = [r for r in rows if r['partition']=='holdout']
    trace = predict(held,freeze)
    held_metrics = summaries(trace)
    table(out/'holdout_policy_comparison.csv',held_metrics)
    save(out/'holdout_predictions.json',trace)
    table(out/'holdout_results.csv',[r | {'experiment':i} for i,m,p in (
        ('E0','C0','original'),('E1','C5','original'),
        ('E2','C0',freeze['selected_new']['C0']),('E3','C5',freeze['selected_new']['C5']))
        for r in held_metrics if (r['method'],r['policy'])==(m,p)])
    for r in rows:
        v = measure(r,freeze['offsets'])
        r.update(C5_outer=float(v[0]) if v is not None else None, C5_inner=float(v[1]) if v is not None else None,
                 offset_scope='fit on declared development only')
    save(out/'washer_measurements.json', rows)
    table(out/'washer_measurements.csv',[{k:v for k,v in r.items() if k!='frozen_yolo'} for r in rows])
    table(out/'distribution.csv',describe(rows,freeze['offsets']))
    table(out/'separation_and_correlation.csv',group_findings(rows,freeze['offsets']))
    table(out/'final_recommendation.csv',[r | {'rank':i,'experiment_status':freeze['status']}
          for i,r in enumerate(freeze['ranking'],1)])
    assert sha(out/'freeze.json')==locked and protected()==load(out/'audit.json')['protected']
    save(out/'holdout_receipt.json',dict(freeze_sha256=locked,held_cache_sha256=sha(CACHE/'retained_scene_validation.json'),
         rows=len(held),groups=len({r['scene_component'] for r in held}),used_for_fitting=False,
         training_and_release_hashes_match=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['fit','evaluate'])
    args = parser.parse_args()
    {'fit':fit,'evaluate':evaluate}[args.phase](RESULTS)
