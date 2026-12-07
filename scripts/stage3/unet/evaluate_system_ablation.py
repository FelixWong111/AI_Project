"""Run E0–E4 with one real YOLO evaluation per approved Val80 image."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from src.evaluator import evaluate
from src.improvements.unet_system_ablation import BOX, MODES, PHASES, SystemAblation, Timing
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend, validate_result
from src.p07_output import COUNT_FIELDS, IMAGE_FIELDS, OBJECT_FIELDS, write_diagnostics
from src.work_orders import load_cases, reference_counts

DATA = ROOT/'datasets/mechanical_components_v2'
VAL = DATA/'public/validation'
ORDERS = DATA/'configs/expected_counts_validation.json'
TRUTH_IMAGES = VAL/'ground_truth_images.csv'
TRUTH_OBJECTS = VAL/'ground_truth_objects.csv'
SETTINGS = ROOT/'config/improvements/unet_system_ablation.json'
OUTPUT = ROOT/'results/stage3/unet_system_ablation'
V2_TABLES = ROOT/('results/baseline3_v2_experiment/size_repair_v2/val_regression/'
                  'baseline3-20261126-103248-747431/predictions')
SCORE_FIELDS = ('detection_id', *BOX, 'score')


def protect(checkpoint):
    registry = load(ROOT/'config/model_registry.json')
    listed = registry['shared_files'] | registry['models']['baseline3']['files']
    paths = set(listed) | {'config/p07.json', 'config/model_registry.json', 'app.py', 'predict.py',
                           'src/p06_geometry.py', 'src/p06_foreground.py', 'src/p07_bridge.py',
                           'src/evaluator.py', 'src/models/baseline3/inference.py'}
    dataset = ROOT/'data/stage3/unet/dataset_v002'
    frozen_split = load(dataset/'cleanup_baseline.json')['frozen_split_sha256']
    paths.update(frozen_split)
    paths.add((dataset/'accepted/instances.json').relative_to(ROOT).as_posix())
    paths.add(checkpoint.relative_to(ROOT).as_posix())
    paths.update(str(p.relative_to(ROOT)) for p in (ORDERS, TRUTH_IMAGES, TRUTH_OBJECTS))
    hashes = {name: sha(ROOT/name) for name in sorted(paths)}
    assert all(hashes[p] == digest for p, digest in (listed | frozen_split).items())
    return hashes


def validate_pair(raw, ref, result, counts):
    assert result['expected_counts'] == counts
    original = [(tuple(o[k] for k in SCORE_FIELDS), o['class_id']) for o in raw['objects']]
    candidate = [(tuple(o[k] for k in SCORE_FIELDS), o['detector_class_id']) for o in result['objects']]
    assert original == candidate, 'YOLO observations changed'
    assert all(o['class_id'] in (0, o['detector_class_id']) for o in result['objects'])
    locked = {o['detection_id'] for o in ref['objects'] if o['class_id'] == 0}
    assert locked <= {o['detection_id'] for o in result['objects'] if o['class_id'] == 0}
    if result['non_catalogue_count'] or any(result['difference'].values()):
        assert result['status'] == 'FAIL'


def execute_scene(experiment, frame, counts, order):
    detector = experiment.native.detector
    detector.synchronize()
    start = perf_counter()
    raw = detector.infer(frame, counts)
    detector.synchronize()
    yolo_time = perf_counter() - start
    ref_time = Timing()
    start = perf_counter()
    ref, baseline = experiment.reference(frame, raw, counts, ref_time)
    validate_result(ref, 'baseline3', frame.shape)
    shared_s = perf_counter() - start
    output = {'E0': (ref, {}, timing_row(yolo_time, shared_s, ref_time, 0., Timing()))}
    validate_pair(raw, ref, ref, counts)
    for mode in order:
        timed = Timing()
        start = perf_counter()
        result, trace = experiment.variant(mode, frame, raw, counts, ref, baseline, timed)
        validate_result(result, 'baseline3', frame.shape)
        detector.synchronize()
        incremental = perf_counter() - start
        validate_pair(raw, ref, result, counts)
        output[mode] = (result, trace, timing_row(yolo_time, shared_s, ref_time, incremental, timed))
    return raw, output


def timing_row(yolo_s, shared_s, shared, incremental_s, incremental):
    return dict(yolo_ms=yolo_s*1000, shared_reference_ms=shared_s*1000, variant_ms=incremental_s*1000,
                **{name+'_ms': (shared.seconds[name]+incremental.seconds[name])*1000 for name in PHASES},
                total_ms=(yolo_s+shared_s+incremental_s)*1000)


def export(directory, cases, predictions, manifest):
    directory.mkdir(parents=True)
    images, objects, counts, timing, diagnostics, traces = [], [], [], [], [], []
    for case, (result, trace, times) in zip(cases, predictions, strict=True):
        name, order = case['image_id'], case['expected_counts']
        image_fields = dict(image_id=name, model_id='baseline3')
        images.append(image_fields | {k: result.get(k) for k in IMAGE_FIELDS[2:]})
        objects.extend(image_fields | {k: o[k] for k in OBJECT_FIELDS[2:]} for o in result['objects'])
        counts.extend(dict(image_id=name, class_id=int(k), observed_count=result['counts'][k],
                           expected_count=order.get(k, 0), difference=result['counts'][k]-order.get(k, 0))
                      for k in '012345')
        timing.append(dict(image_id=name, status=result['status'], **times))
        diagnostics.append((name, order, result))
        traces.append(dict(image_id=name, **trace))
    assert list(counts[0]) == list(COUNT_FIELDS)
    for filename, records in [('images', images), ('objects', objects), ('counts', counts), ('timing', timing)]:
        write_csv(directory/(filename+'.csv'), records)
    write_diagnostics(directory, diagnostics, manifest)
    save(directory/'replacement_trace.json', traces)


def summarize_results(out, mode):
    pred = out/mode/'predictions'
    scoring = out/mode/'evaluation'
    summary = evaluate(TRUTH_IMAGES, TRUTH_OBJECTS, ORDERS, pred, scoring)['image_level_details']
    with (scoring/'object_scoring.log').open('w', encoding='utf8') as log:
        subprocess.run([sys.executable, '-B', str(ROOT/'p08_object_observations.py'), '--dataset', str(VAL),
                        '--predictions-dir', str(pred), '--output', str(scoring/'object_observations.json'),
                        '--details-output', str(scoring/'object_details.json')], cwd=ROOT, stdout=log, check=True)
    trace = load(pred/'replacement_trace.json')
    changes = Counter()
    for item in trace:
        for event in item.get('events', []):
            family = 'washer' if event['detector_class_id'] == 5 else 'screw'
            for evidence in ('size', 'foreground'):
                state = event[evidence]
                if state == 'NOT_REQUESTED':
                    continue
                changes[f'{family}_{evidence}_{state.lower()}'] += 1
                if state == 'FALLBACK':
                    changes[f'fallback/{family}/{evidence}/{event[evidence+"_reason"]}'] += 1
    times = read_csv(pred/'timing.csv')
    return dict(metrics=summary, id0=load(scoring/'object_observations.json')['classes']['0'],
                triggers=dict(changes), latency={column: dict(
                    median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95, method='linear')))
                    for column in times[0] if column.endswith('_ms')
                    for values in [[float(row[column]) for row in times]]})


def decision_trace(reference, result):
    base, new = reference['inspection'], result['inspection']
    a, b = base['foreground'], new['foreground']
    changed = []
    for old, candidate in zip(reference['objects'], result['objects'], strict=True):
        first, second = old['size_evidence'], candidate['size_evidence']
        if first['conclusion'] != second['conclusion'] or first.get('details') != second.get('details'):
            changed.append(dict(detection_id=old['detection_id'], cid=old['detector_class_id'],
                                old_conclusion=first['conclusion'], new_conclusion=second['conclusion'],
                                old_dimensions=first.get('details', []), new_dimensions=second.get('details', []),
                                old_quality_reason=first.get('reason', ''), new_quality_reason=second.get('reason', '')))
    category = sorted({k for item in changed for k in item['old_dimensions']+item['new_dimensions']
                       if k in ('underhead_length', 'thread_major_diameter', 'outer_diameter',
                                'inner_diameter', 'across_flats')})
    if any(x['old_quality_reason'] != x['new_quality_reason'] for x in changed):
        category.append('MEASUREMENT_QUALITY')
    if a.get('measured_shape_support') != b.get('measured_shape_support'):
        category.append('LOCAL_FOREGROUND')
    if a.get('residual_regions') != b.get('residual_regions'):
        category.append('GLOBAL_RESIDUAL')
    return dict(changed_evidence=category, yolo_changes=False,
                size_changes=changed, old_residuals=a.get('residual_regions', []),
                new_residuals=b.get('residual_regions', []),
                old_reasons=base['decision_failure_reasons']+base['decision_review_reasons'],
                new_reasons=new['decision_failure_reasons']+new['decision_review_reasons'])


def compare(out, cases, runs):
    truth = {r['image_id']: r['ground_truth_label'] for r in read_csv(TRUTH_IMAGES)}
    assert len(truth) == 80 and set(truth.values()) == {'PASS', 'FAIL'}
    details, rows, outcomes = [], [], {}
    for mode in MODES:
        if mode == 'E0':
            continue
        diff = Counter()
        for c, (prior, _, _), (after, trace, _) in zip(cases, runs['E0'], runs[mode], strict=True):
            name = c['image_id']
            expected = truth[name]
            old, new = prior['status'], after['status']
            diff['recovered_true_pass'] += int(old == 'REVIEW' and new == expected == 'PASS')
            diff['exited_original_review'] += int(old == 'REVIEW' and new != old)
            diff['lost_correct_pass'] += int(old == expected == 'PASS' and new != old)
            diff['lost_correct_fail'] += int(old == expected == 'FAIL' and new != old)
            diff['new_false_pass'] += int(expected == 'FAIL' and new == 'PASS' and new != old)
            diff['new_false_fail'] += int(expected == 'PASS' and new == 'FAIL' and new != old)
            if old == 'REVIEW' or old != new:
                detail = dict(image_id=name, mode=mode, truth=expected, e0=old, candidate=new,
                              **decision_trace(prior, after))
                details.append(detail | {'replacement_events': trace['events']})
                rows.append({k: detail[k] for k in ('image_id', 'mode', 'truth', 'e0', 'candidate')} | {
                    'evidence': ' | '.join(detail['changed_evidence']),
                    'old_reasons': ' | '.join(detail['old_reasons']), 'new_reasons': ' | '.join(detail['new_reasons'])})
        outcomes[mode] = dict(diff)
    write_csv(out/'review_and_transitions.csv', rows)
    save(out/'transition_evidence.json', details)
    return outcomes


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    cases = load_cases(ORDERS)
    if len(cases) != 80 or any(c['expected_counts'] != reference_counts() for c in cases):
        raise ValueError('Expected frozen fixed-order Val80')
    for case in cases:
        image = (VAL/'images'/case['image_id']).resolve()
        if image.parent != (VAL/'images').resolve() or not image.is_file():
            raise ValueError('Input outside the exact approved validation directory')
    settings = load(SETTINGS)
    checkpoint = ROOT/settings['checkpoint']
    if sha(checkpoint) != settings['checkpoint_sha256']:
        raise ValueError('Frozen U-Net checkpoint SHA256 mismatch')
    before = protect(checkpoint)
    out = OUTPUT/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8])
    out.mkdir(parents=True)
    backend = load_backend('real', 'baseline3', load(ROOT/'config/p07.json'))
    experiment = SystemAblation(backend.native, checkpoint, settings)
    order = [m for m in MODES if m != 'E0']
    manifest = dict(split='public/validation', n=len(cases), model='Baseline3 v2 + research-only U-Net C',
                    settings=settings, experiment_config_sha256=sha(SETTINGS), protected_sha256=before,
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    software=dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                                  opencv=cv2.__version__, platform=platform.platform(), cpu=platform.processor(),
                                  gpu=torch.cuda.get_device_name(experiment.device)),
                    modes={m: [sorted(v) for v in sources] for m, sources in MODES.items()},
                    timing='Decode excluded. CUDA-synchronized shared measured YOLO + measured fresh v2 guard '
                           'and geometry/foreground + actual incremental variant pass. Independent U-Net forward '
                           'per variant, rotating execution order, three warmup images, no IO/GUI',
                    formal_test='NOT_RUN', reserved='NOT_ACCESSED')
    save(out/'experiment.json', manifest)
    print('Val80 experiment', out, flush=True)
    runs = {mode: [] for mode in MODES}
    snapshots = []
    for i, case in enumerate(cases[:settings['warmup_images']]+cases):
        name = case['image_id']
        rotated = i % len(order)
        frame = load_image_bgr(str(VAL/'images'/name))
        raw, candidates = execute_scene(experiment, frame, case['expected_counts'], order[rotated:]+order[:rotated])
        if i < settings['warmup_images']:
            print('Warmup', name, flush=True)
            continue
        snapshots.append(dict(image_id=name, objects=raw['objects'], raw_counts=raw['counts']))
        for mode, result in candidates.items():
            runs[mode].append(result)
        print(len(snapshots), name, *(candidates[k][0]['status'] for k in MODES), flush=True)

    save(out/'frozen_yolo.json', snapshots)
    for mode in MODES:
        export(out/mode/'predictions', cases, runs[mode], dict(manifest, variant=mode))
    parity = {name: read_csv(out/'E0/predictions'/name) == read_csv(V2_TABLES/name)
              for name in ('images.csv', 'objects.csv', 'counts.csv')}
    assert all(parity.values()), f'Frozen Val80 parity error: {parity}'
    summaries = {mode: summarize_results(out, mode) for mode in MODES}
    transitions = compare(out, cases, runs)
    manifest.update(frozen_e0_csv_parity=parity, protected_sha256_after_match=before == protect(checkpoint),
                    common_yolo_per_scene=True, raw_yolo_sha256=sha(out/'frozen_yolo.json'))
    assert manifest['protected_sha256_after_match']
    save(out/'experiment.json', manifest)
    save(out/'summary.json', dict(modes=summaries, transitions=transitions))
    print('Saved E0–E4:', out, flush=True)


if __name__ == '__main__':
    main()
