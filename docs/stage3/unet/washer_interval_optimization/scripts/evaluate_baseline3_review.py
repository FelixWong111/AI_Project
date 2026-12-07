"""Replay the frozen Val80 image decisions and inspect washer REVIEW evidence."""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from audit_washer_data import ROOT, load, protected, read_csv, save, sha, table
from decision_policies import measure
from run_experiment import RESULTS, classify, extract
from src.evaluator import iou

ABLATION = ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
LEGACY = ROOT/('results/baseline3_v2_experiment/size_repair_v2/val_regression/'
               'baseline3-20261126-103248-747431/predictions')
TRUTH = ROOT/'datasets/mechanical_components_v2/public/validation/ground_truth_objects.csv'
BOX = ('xmin','ymin','xmax','ymax')
UNRESOLVED = {'UNMEASURABLE','BORDERLINE_MEASUREMENT','SPEC_REFERENCE_CONFLICT'}


def match_by_box(objects, truth):
    if not objects or not truth:
        return []
    overlaps = np.array([[iou([p[k] for k in BOX],[float(g[k]) for k in BOX])
                         for g in truth] for p in objects])
    a,b = linear_sum_assignment(-np.where(overlaps>=.5,overlaps,0))
    return [(objects[i],truth[j]) for i,j in zip(a,b) if overlaps[i,j]>=.5]


def gate(result, obj, freeze):
    inspection = result['inspection']
    idx = obj['detection_id']
    blocked = []
    if freeze['system_gate']=='CLOSED':
        blocked.append('NOT_FIT_FROM_DEVELOPMENT')
    if (result['non_catalogue_count'] or any(result['difference'].values())
            or inspection['failure_reasons']):
        blocked.append('ORIGINAL_HARD_FAIL')
    if not inspection['calibration_compatible']:
        blocked.append('CALIBRATION_FRAME_MISMATCH')
    if not inspection['foreground']['counts_complete'] or inspection['foreground']['residual_regions']:
        blocked.append('FROZEN_FOREGROUND_UNRESOLVED')
    if any(other['detection_id']!=idx and other['size_evidence']['conclusion'] in UNRESOLVED
           for other in result['objects']):
        blocked.append('OTHER_PART_REVIEW')
    return blocked


def main(out=RESULTS):
    freeze = load(out/'freeze.json')
    freeze_hash = sha(out/'freeze.json')
    assert load(out/'holdout_receipt.json')['freeze_sha256']==freeze_hash
    assert freeze['system_gate']=='CLOSED', 'This replay implements the frozen NOT_FIT research gate.'
    prediction_dir = ABLATION/'E0/predictions'
    parity = {f:read_csv(prediction_dir/f)==read_csv(LEGACY/f)
              for f in ('images.csv','objects.csv','counts.csv')}
    assert all(parity.values())
    e0_rows = read_csv(prediction_dir/'images.csv')
    outcomes = {r['image_id']:r['ground_truth_label'] for r in
                read_csv(ABLATION/'E0/evaluation/per_image.csv')}
    raw = {r['image_id']:r['objects'] for r in load(ABLATION/'frozen_yolo.json')}
    diag = {r['image_id']:r['result'] for r in load(prediction_dir/'diagnostics.json')['images']}
    unet_path = ABLATION/'E2/predictions/replacement_trace.json'
    unet = {r['image_id']:{o['detection_id']:o for o in r['events']} for r in load(unet_path)}
    variants = {'B3_C0_NEW':('C0',freeze['selected_new']['C0']),
                'B3_C5_ORIGINAL':('C5','original'),
                'B3_C5_NEW':('C5',freeze['selected_new']['C5'])}
    cases, traces = [], []
    for original in e0_rows:
        name = original['image_id']
        result = diag[name]
        assert result['status']==original['status']
        dets = {o['detection_id']:o for o in raw[name]}
        targets = []
        if original['status']=='REVIEW':
            targets = [obj for obj in result['objects'] if obj['detector_class_id']==5
                       and obj['size_evidence']['conclusion'] in UNRESOLVED]
        for obj in targets:
            idx = obj['detection_id']
            e = unet[name].get(idx,{})
            attempt = e.get('proposed_measurement') or {}
            if e:
                assert e['box']==[dets[idx][k] for k in BOX]
            record = extract(dict(image_id=name,scene_component=name,truth_id=None,
                                  partition='val80_regression',specimen_id='UNKNOWN',roi_route='FROZEN_YOLO'),
                dict(status=attempt.get('status') if e.get('size')=='APPLIED' else 'UNMEASURABLE',
                     quality=attempt.get('diagnostics',{}),dimensions=attempt.get('dimensions',{}),
                     reason=e.get('size_reason') or ('NO_RELIABLE_UNET_EVIDENCE' if not attempt else '')))
            candidates = {tag:classify(record,model,policy,freeze) for tag,(model,policy) in variants.items()}
            traces.append(dict(image_id=name,detection_id=idx,raw_box=dets[idx],candidate=candidates,
                gate=gate(result,obj,freeze),original_size=obj['size_evidence'],
                kept_foreground=result['inspection']['foreground'],retained_status=original['status']))
        cases.append(dict(image_id=name,expected=outcomes[name],B3_FROZEN=original['status'],
            **dict.fromkeys(variants,original['status']),
            washer_size_review_targets=len(targets),applied_replacements=0,
            reason='|'.join(result['inspection'].get('decision_review_reasons',[]))))
    assert len(cases)==80 and all(r['B3_FROZEN']==b['status'] for r,b in zip(cases,e0_rows,strict=True))

    truth = defaultdict(list)
    for row in read_csv(TRUTH):
        if row['ignore']!='1':
            truth[row['image_id']].append(row)
    associations = []
    for row in cases:
        name = row['image_id']
        for obj, gt in match_by_box(diag[name]['objects'],truth[name]):
            if gt['class_id'] in ('0','5'):
                associations.append(dict(image_id=name,truth_object=gt['object_id'],gt_id=gt['class_id'],
                    detector_id=obj['detection_id'],predicted_class=obj['class_id'],status=row['B3_FROZEN'],
                    id0_subtype='UNKNOWN' if gt['class_id']=='0' else '',no_change=True))
    legal_on_pass = sum(r['gt_id']=='5' and r['predicted_class']==5 and r['status']=='PASS' for r in associations)
    details = []
    for variant in ('B3_FROZEN',*variants):
        stats = Counter((r['expected'],r[variant]) for r in cases)
        cpass,cfail = stats['PASS','PASS'],stats['FAIL','FAIL']
        fp,ff = stats['FAIL','PASS'],stats['PASS','FAIL']
        review = sum(r[variant]=='REVIEW' for r in cases)
        details.append(dict(variant=variant,n=80,accuracy=(cpass+cfail)/80,False_PASS=fp,False_FAIL=ff,
            REVIEW=review,Correct_PASS=cpass,Correct_FAIL=cfail,coverage=(80-review)/80,
            accepted_ID5_on_PASS=legal_on_pass,ID0_small_washer_rejected='NOT_AVAILABLE_NO_SUBTYPE',
            matched_all_ID0_rejected=sum(r['gt_id']=='0' and r['predicted_class']==0 and r['status']=='FAIL'
                                         for r in associations),
            REVIEW_washer_targets=len(traces),recovered_washer_REVIEW=0,
            state='FROZEN_BASELINE_REPLAY' if variant=='B3_FROZEN' else 'SHADOW_ONLY_GATE_CLOSED'))
    assert [details[0][k] for k in ('accuracy','False_PASS','False_FAIL','REVIEW','Correct_PASS')]==[
        .7875,0,2,15,23]
    table(out/'val80_regression.csv',details)
    table(out/'val80_per_image.csv',cases)
    table(out/'val80_object_associations.csv',associations)
    save(out/'val80_washer_evidence.json',traces)
    assert sha(out/'freeze.json')==freeze_hash and protected()==load(out/'audit.json')['protected']
    save(out/'val80_receipt.json',dict(parity=parity,freeze_sha256=freeze_hash,rows=len(cases),
        labelled_washers=sum(g['class_id']=='5' for gs in truth.values() for g in gs),
        labelled_ID0_all_subtypes=sum(g['class_id']=='0' for gs in truth.values() for g in gs),
        true_ID5_with_size_review=sum(any(a['image_id']==r['image_id'] and a['detector_id']==r['detection_id']
                                        and a['gt_id']=='5' for a in associations) for r in traces),
        auxiliary_acceptance={v:sum(r['candidate'][v]['pred']=='PASS' for r in traces) for v in variants},
        foreground_blocked=sum('FROZEN_FOREGROUND_UNRESOLVED' in r['gate'] for r in traces),
        other_part_blocked=sum('OTHER_PART_REVIEW' in r['gate'] for r in traces),
        truth_used_only_for_post_decision_scoring=True,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (
            prediction_dir/'images.csv',prediction_dir/'counts.csv',prediction_dir/'objects.csv',
            prediction_dir/'diagnostics.json',unet_path,ABLATION/'frozen_yolo.json',TRUTH)},
        production_hashes_match=True))
    print(f'Val80 parity {parity}. Washer size REVIEW targets: {len(traces)}. Final promotions: 0.')


if __name__=='__main__':
    main()
