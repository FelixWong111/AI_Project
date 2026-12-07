"""Score saved predictions and export scene-level and object-level evidence."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from audit import GT, HERE, NAMES, REFERENCE, load, read_csv, write_csv, save, sha, validate_lock
from compare import BOX, PREDICTED, boxes, by_id, coordinates, iou, read_trace


def assignment(predictions, targets):
    """Keep a one-to-one localization match at IoU >= 0.5, independent of class."""
    if not predictions or not targets:
        return {}
    m = np.array([[iou(coordinates(t), coordinates(p)) for p in predictions] for t in targets])
    eligible = m >= .5
    weights = np.where(eligible, m + len(targets) + 1, 0.)
    return {t:(predictions[p],float(m[t,p])) for t,p in zip(*linear_sum_assignment(-weights)) if eligible[t,p]}


def trim(pred):
    return dict(final=pred['final'], review_reasons=pred['reasons'], failure_reasons=pred['failures'],
                foreground_reason=pred['foreground_reason'], foreground_clear=pred['foreground_clear'],
                original_foreground_support=pred['foreground_support'], calibration_compatible=pred['calibration_compatible'],
                measurements=[dict(detection_id=x['detection_id'],class_id=x['class_id'],
                                   size_evidence=x.get('size_evidence')) for x in pred['objects']],
                observed_counts=pred['observed_counts'], difference=pred['difference'],
                excluded_px=pred['residual_excluded'], before_px=pred['residual_before'], after_px=pred['residual_remaining'],
                auxiliary_ms=pred['auxiliary_ms'], semantic_ms=pred['semantic_ms'], processing_ms=pred['processing_ms'])


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':')) if isinstance(value,(dict,list)) else value


def score(out):
    lock = validate_lock(out)
    preflight = load(out/'val80_preflight.json')
    assert preflight['parity']=='EXACT' and preflight['freeze_sha256']==sha(out/'frozen_candidate_manifest.json')
    images = by_id(read_csv(GT/'ground_truth_images.csv'))
    evidence = by_id(read_trace(out/'inference_trace.jsonl'))
    assert set(images) == set(evidence)
    gt_boxes = boxes(read_csv(GT/'ground_truth_objects.csv'))
    frames, objects, transitions, latencies = [], [], [], []
    for name,r in evidence.items():
        gt = images[name]
        truth = gt['ground_truth_label']
        native = [x for x in gt_boxes[name] if x['ignore']=='0']
        observed = Counter(o['class_id'] for o in native)
        id0_type = gt['non_catalogue_type']
        common = dict(image_id=name, scene_id=gt['scene_id'], scene_group=gt['scene_group_id'], condition=gt['condition'],
                      scenario_type=gt['scenario_type'], ground_truth=truth, gt_id0=observed['0'], non_catalogue_type=id0_type,
                      extra_catalogue=any(observed[k]>v for k,v in REFERENCE.items()),
                      missing_catalogue=any(observed[k]<v for k,v in REFERENCE.items()),
                      order_mismatch=any(observed[k]!=v for k,v in REFERENCE.items()),
                      declared_wrong_spec=any(t in id0_type for t in ('M4_','M4x40','M6_cap')),
                      truth_counts={k:observed[k] for k in '012345'}, expected_counts=REFERENCE)
        record = common | dict(yolo=r['shared_yolo'], h3_quality=r['h3_events'],
                               aperture_sites=[{k:v for k,v in e.items() if k!='hole_rle'} for e in r['qualified_sites']])
        status = []
        for mode,p in r['outcomes'].items():
            assert mode in NAMES and p['final'] in PREDICTED
            status.append(p['final'])
            data = trim(p)
            matched = assignment(p['objects'],native)
            matched0 = sum(t in matched and matched[t][0]['class_id']==0 for t,gt_obj in enumerate(native) if gt_obj['class_id']=='0')
            record.update({mode+'_'+k:v for k,v in data.items()})
            record[mode+'_localized_id0'] = matched0
            for t,o in enumerate(native):
                if o['class_id']!='0':
                    continue
                matched_obj, overlap = matched.get(t, ({},None))
                rejected = matched_obj.get('class_id')==0 and p['final']=='FAIL'
                objects.append(dict(image_id=name,scene_id=gt['scene_id'],scheme=mode,gt_object_id=o['object_id'],
                                    scene_id0_type=id0_type,matched_detection_id=matched_obj.get('detection_id'),
                                    predicted_class_id=matched_obj.get('class_id'),iou=overlap,final=p['final'],id0_rejected=rejected))
            timing = r['timings']
            latencies.append(dict(image_id=name, scheme=mode, condition=gt['condition'], baseline_review=r['outcomes']['A']['final']=='REVIEW',
                                  h3_forward=(mode!='A' and timing['unet_forward_ms']>0), processing_ms=p['processing_ms'],
                                  auxiliary_ms=p['auxiliary_ms'], semantic_ms=p['semantic_ms'], yolo_ms=r['yolo_ms'],
                                  forward_ms=timing['unet_forward_ms'] if mode!='A' else 0.,
                                  outer_ms=timing['outer192_ms'] if mode!='A' else 0., hole_ms=timing['hole256_ms'] if mode!='A' else 0.,
                                  native_ms=timing['base_ms']))
        assert len(status)==len(NAMES)
        flags = [k for k in NAMES if record[k+'_final']!=truth]
        reasons = [f"{k} {record[k+'_failure_reasons'] or record[k+'_review_reasons']}" for k in NAMES if record[k+'_final']!=truth]
        transitions.append(dict(image_id=name, scene_id=gt['scene_id'], condition=gt['condition'], ground_truth=truth,
            **dict(zip(NAMES,status,strict=True)), changed=len(set(status))>1, errors=' '.join(flags),
            change_reason=' | '.join(reasons), B_residual_px=record['B_after_px'],
            C_residual_px=record['C_after_px'], D_residual_px=record['D_after_px'], E_residual_px=record['E_after_px']))
        frames.append(record)
    write_csv(out/'per_image_results.csv',[{k:compact(v) for k,v in r.items()} for r in frames])
    write_csv(out/'cross_comparison.csv',transitions)
    write_csv(out/'id0_instances.csv',objects)
    write_csv(out/'latency_per_image.csv',latencies)
    metrics, matrix, latency, anomaly = [], [], [], []
    scopes = ['overall',*sorted({r['condition'] for r in frames})]
    for scope in scopes:
        subset = [r for r in frames if scope=='overall' or r['condition']==scope]
        for k in NAMES:
            c = Counter((r['ground_truth'],r[k+'_final']) for r in subset)
            correct = c['PASS','PASS']+c['FAIL','FAIL']
            review = c['PASS','REVIEW']+c['FAIL','REVIEW']
            errors = c['PASS','ERROR']+c['FAIL','ERROR']
            ns0 = {r['image_id'] for r in subset if r['gt_id0']}
            instances = [r for r in objects if r['scheme']==k and r['image_id'] in ns0]
            zero = Counter(r['final'] for r in instances)
            idem = sum(r['id0_rejected'] for r in instances)
            metrics.append(dict(scope=scope,scheme=k,name=NAMES[k],images=len(subset),accuracy=correct/len(subset),
                correct_PASS=c['PASS','PASS'],correct_FAIL=c['FAIL','FAIL'],false_PASS=c['FAIL','PASS'],false_FAIL=c['PASS','FAIL'],
                review=review,error=errors,pass_rate=(c['PASS','PASS']+c['FAIL','PASS'])/len(subset),
                coverage=(len(subset)-review-errors)/len(subset),id0_instances=len(instances),id0_localized_and_rejected=idem,
                id0_not_localized_as_id0=len(instances)-sum(r['predicted_class_id']==0 for r in instances),
                id0_instances_in_pass_scenes=zero['PASS'],id0_instances_in_review_scenes=zero['REVIEW'],
                id0_scenes=len(ns0),id0_scenes_failed=sum(r['ground_truth']=='FAIL' and r[k+'_final']=='FAIL' for r in subset if r['image_id'] in ns0),
                improved_vs_A=sum(r['A_final']!=r['ground_truth']==r[k+'_final'] for r in subset),
                degraded_vs_A=sum(r['A_final']==r['ground_truth']!=r[k+'_final'] for r in subset),
                new_correct_pass_vs_H3=sum(r['B_final']!='PASS' and r['ground_truth']==r[k+'_final']=='PASS' for r in subset),
                degraded_vs_H3=sum(r['B_final']==r['ground_truth']!=r[k+'_final'] for r in subset)))
            for truth in ('PASS','FAIL'):
                matrix.append(dict(scope=scope,scheme=k,ground_truth=truth,**{s:c[truth,s] for s in PREDICTED}))
            for criterion,filter_by in [('ID0',lambda x: x['gt_id0']>0),('WRONG_SPEC_DECLARED',lambda x:x['declared_wrong_spec']),
                                       ('EXTRA_CATALOGUE',lambda x:x['extra_catalogue']),('MISSING_CATALOGUE',lambda x:x['missing_catalogue']),
                                       ('COUNT_ORDER_MISMATCH',lambda x:x['order_mismatch'])]:
                v=Counter(r[k+'_final'] for r in subset if filter_by(r))
                anomaly.append(dict(scope=scope,scheme=k,truth_check=criterion,scenes=sum(v.values()),
                                    **{s:v[s] for s in PREDICTED}))
    for k in NAMES:
        selected = [r for r in latencies if r['scheme']==k]
        for phase, column, filt in [('full','processing_ms',lambda r:True),
                      ('baseline_review','processing_ms', lambda r:r['baseline_review']),
                      ('actual_unet_frames','processing_ms', lambda r:r['h3_forward']),
                      ('unet_forward','forward_ms', lambda r:r['h3_forward']),
                      ('unet_outer192','outer_ms', lambda r:r['outer_ms']>0.),
                      ('unet_hole256','hole_ms', lambda r:r['hole_ms']>0.),
                      ('auxiliary_increment','auxiliary_ms', lambda r:r['h3_forward']),
                      ('semantic_increment','semantic_ms', lambda r:r['semantic_ms']>0.)]:
            values = [r[column] for r in selected if filt(r)]
            median,p95 = map(float,np.percentile(values,[50,95],method='linear')) if values else (None,None)
            latency.append(dict(scheme=k,phase=phase,frames=len(values),median_ms=median,p95_ms=p95))
    write_csv(out/'scheme_metrics.csv',metrics)
    write_csv(out/'confusion_matrices.csv',matrix)
    write_csv(out/'anomaly_breakdown.csv',anomaly)
    write_csv(out/'latency_report.csv',latency)
    for r in metrics:
        if r['scope']=='overall':
            print(r)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    score(parser.parse_args().out)
