"""Audit the existing C5 run and replay only the revised conflict handling."""
from collections import Counter
import sys

import numpy as np

from audit_washer_data import CACHE, GEO, HERE, ROOT, load, protected, read_csv, save, sha, table
from run_experiment import BANDS, RESULTS, SPECS, summaries
from src.models.baseline3.size_repaired import assess

GEOMETRY_STUDY = HERE.parent/'geometry_aware_optimization'
sys.path.insert(0, str(GEOMETRY_STUDY/'scripts'))
from geometry import ellipse_candidates, entry
from matrix import estimated

sys.path.pop(0)

METHODS = (('W1','W1-D-minor','outer'), ('W2','W2-B','inner'))
KEYS = ('outer','inner')
OUT = RESULTS/'revised_protocol'


def historic_method_rows(part, rows):
    source = {r['image_id']:r['methods']['unet'] for r in load(CACHE/part)}
    for row in rows:
        m = source[row['image_id']]
        if row['measurement_quality']!='MEASURED_CANDIDATE':
            continue
        # Call the original C5 implementation on the cached common ellipse evidence.
        axes, _ = ellipse_candidates({'diagnostics':m['quality']})
        baseline = {key:entry(m['dimensions'][d+'_diameter']['mm_estimate'])
                    for key,_,d in METHODS}
        yield row, dict(cid=row['truth_id'],specimen=row['specimen_id'],c0=baseline,candidates=axes)


def compare_historic_implementation(rows):
    settings = load(GEOMETRY_STUDY/'configs/experiment_protocol.json')
    dev = list(historic_method_rows('development.json',
                                  [r for r in rows if r['source_split']=='development']))
    pairs = [(r,y) for r,y in dev if r['partition']=='development' and r['truth_id']=='5'
             and r['annotation_quality']=='ACCEPTED_POLYGON' and r['roi_route']=='FROZEN_YOLO']
    train = [y for _,y in pairs]
    reference = {(r['image_id'],r['method']):r for r in load(RESULTS/'development_predictions.json')
                 if r['policy']=='original'}
    verified = Counter()
    for row, model in dev:
        if row['partition']=='development':
            fold = [y for r,y in pairs if r['scene_component']!=row['scene_component']]
            for key, method, component in METHODS:
                v = estimated(model,key,method,fold,settings)
                assert np.isclose(v['value'],reference[row['image_id'],'C5'][component+'_mm'],atol=1e-9)
            verified['development_out_of_fold'] += 1
    held = list(historic_method_rows('retained_scene_validation.json',
                                   [r for r in rows if r['partition']=='holdout']))
    for row, model in [*dev,*held]:
        for key, method, component in METHODS:
            assert np.isclose(model['c0'][key]['value'],row['C0_'+component],atol=1e-9)
            v = estimated(model,key,method,train,settings)
            assert np.isclose(v['value'],row['C5_'+component],atol=1e-9)
        verified[row['partition']+'_frozen'] += 1
    return dict(verified)


def revise_d(item):
    trace = item['trace']
    if item['policy']!='D_assisted_rejection' or not trace:
        return item
    labels = {trace[d][0] for d in KEYS}
    if labels=={'PASS','FAIL'}:
        return item | dict(pred='REVIEW',reason='DIMENSION_CONFLICT',
                           previous_pred=item['pred'])
    return item


def export_development_and_holdout():
    stats = {}
    for key,source in [('development','development_predictions.json'),('holdout','holdout_predictions.json')]:
        previous = load(RESULTS/source)
        updated = [revise_d(r) for r in previous]
        stats[key] = sum(a['pred']!=b['pred'] for a,b in zip(previous,updated,strict=True))
        d = [r for r in updated if r['policy']=='D_assisted_rejection']
        table(OUT/f'{key}_policy_D.csv',[{k:v for k,v in r.items() if k!='trace'} |
              {dim:r['trace'].get(dim,[None])[0] for dim in KEYS} for r in d])
        table(OUT/f'{key}_strategy_comparison.csv',summaries(updated))
    return stats


def supplemental_conflict(old, prediction):
    trace = prediction['trace']
    if not trace:
        return ['MISSING_OR_UNRELIABLE_UNET_EVIDENCE']
    axis_verdicts, boundary = [], []
    for key in KEYS:
        dim = key+'_diameter'
        if old:
            limit = BANDS['5'][dim]
            lo,hi = trace['uncertainty'][dim]['local_repeatability_interval_mm']
            value = prediction[key+'_mm']
            measurement = dict(status='MEASURED_CANDIDATE',dimensions={dim:{'mm_estimate':value}},
                               diagnostics={'quality_valid_for_rejection':True,
                                            'measurement_uncertainty_mm':max(hi-value,value-lo)})
            result, _, _ = assess(measurement,5,{'5':{dim:limit}},SPECS)
            axis_verdicts.append({'WITHIN_DEVELOPMENT_BAND':'PASS',
                                  'OUTSIDE_DEVELOPMENT_BAND':'FAIL'}.get(result,'REVIEW'))
            boundary.append(lo<=limit['min_mm']<=hi or lo<=limit['max_mm']<=hi)
        else:
            verdict,reason = trace[key]
            axis_verdicts.append(verdict)
            boundary.append(reason=='ACCEPTANCE_EDGE')
    reasons = []
    if set(axis_verdicts)=={'PASS','FAIL'}:
        reasons.append('DIMENSION_CONFLICT')
    if any(boundary):
        reasons.append('ACCEPTANCE_EDGE')
    return reasons


def review_replay():
    pairs = load(RESULTS/'val80_washer_evidence.json')
    per_image = {r['image_id']:r for r in read_csv(RESULTS/'val80_per_image.csv')}
    assert len(pairs)==len({r['image_id'] for r in pairs})==9
    checks, summary = [], []
    for candidate in ('B3_C5_ORIGINAL','B3_C5_NEW'):
        result = []
        for row in pairs:
            p = row['candidate'][candidate]
            hidden_only = supplemental_conflict(candidate=='B3_C5_ORIGINAL',p)
            evidence = 'REVIEW' if hidden_only else p['pred']
            production_blockers = [g for g in row['gate'] if g!='NOT_FIT_FROM_DEVELOPMENT']
            # Counterfactual removes only the experimental NOT_FIT gate. The
            # remaining business checks come from original geometry and foreground.
            bypass_fit_only = 'REVIEW' if production_blockers else evidence
            name = row['image_id']
            result.append(dict(image_id=name,prediction_variant=candidate,
                outer_mm=p['outer_mm'],inner_mm=p['inner_mm'],dimension_only=p['pred'],
                with_conflict_boundary_guard=evidence,
                supplementary_reasons='|'.join(hidden_only),
                frozen_business_blockers='|'.join(production_blockers),
                outcome_without_experimental_gate=bypass_fit_only,final=per_image[name][candidate]))
        checks.extend(result)
        summary.append(dict(candidate=candidate,washer_size_reviews=len(result),
                            pure_size_pass=sum(x['dimension_only']=='PASS' for x in result),
                            dimension_pass_after_conflict_boundary_guard=sum(
                                x['with_conflict_boundary_guard']=='PASS' for x in result),
                            recoverable_even_without_NOT_FIT_gate=sum(
                                x['outcome_without_experimental_gate']=='PASS' for x in result),
                            actual_recoveries=sum(x['final']=='PASS' for x in result)))
    table(OUT/'val80_review_guard.csv',checks)
    table(OUT/'val80_review_guard_summary.csv',summary)
    return summary


def measured_export(rows):
    table(OUT/'washer_measurements.csv',[
        {k:v for k,v in r.items() if k!='frozen_yolo'} | {
            'nominal_outer_diameter':float(r['outer_diameter_ground_truth']),
            'nominal_inner_diameter':float(r['inner_diameter_ground_truth']),
            'outer_bias':None if r['C5_outer'] is None else r['C5_outer']-float(r['outer_diameter_ground_truth']),
            'inner_bias':None if r['C5_inner'] is None else r['C5_inner']-float(r['inner_diameter_ground_truth']),
            'bias_reference':'C5 frozen value minus given nominal, projected mm'}
        for r in rows])


def main():
    assert (HERE/'data_audit.md').is_file()
    freeze_hash = sha(RESULTS/'freeze.json')
    assert all(load(RESULTS/name)['freeze_sha256']==freeze_hash for name in
               ('holdout_receipt.json','val80_receipt.json'))
    assert revise_d(dict(policy='D_assisted_rejection',pred='FAIL',
                         trace={'outer':['PASS'],'inner':['FAIL']}))['pred']=='REVIEW'
    rows = load(RESULTS/'washer_measurements.json')
    history = compare_historic_implementation(rows)
    OUT.mkdir(exist_ok=True)
    measured_export(rows)
    delta = export_development_and_holdout()
    val = review_replay()
    assert protected()==load(RESULTS/'audit.json')['protected']
    assert all(x['recoverable_even_without_NOT_FIT_gate']==0 for x in val)
    assert sha(RESULTS/'freeze.json')==freeze_hash
    save(OUT/'replay_receipt.json',dict(freeze_sha256=freeze_hash,implementation_parity=history,
        policy_D_prediction_changes=delta,val80=val,independent_test='NOT_AVAILABLE',
        unchanged_protected_files=True,parameter_selection_or_refitting=False,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (
            CACHE/'development.json', CACHE/'retained_scene_validation.json',
            GEO/'measurements_cache.json',GEOMETRY_STUDY/'scripts/geometry.py',
            GEOMETRY_STUDY/'scripts/matrix.py',RESULTS/'development_predictions.json',
            RESULTS/'holdout_predictions.json',RESULTS/'val80_washer_evidence.json')}))
    print('C5 implementation parity',history)
    print('Policy D changed rows',delta)
    print('Val80 revised guards',val)


if __name__=='__main__':
    main()
