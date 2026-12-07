"""Review the E1 regressions, test S2 on development data, then score Val80."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from scripts.stage3.oracle_contours import associate, measure
from scripts.stage3.unet.evaluate_system_ablation import (
    ORDERS, SETTINGS as UNET_SETTINGS, TRUTH_IMAGES, VAL, export, protect, summarize_results,
    timing_row, validate_pair,
)
from scripts.stage3.unet.s2_screw_refinement.pipeline import ScrewStudy
from scripts.stage3.unet.train import load_rows
from scripts.stage3.unet.v002_evaluate import OUT as SEGMENTATION_RUN
from src.improvements.unet_system_ablation import BOX, SCREWS, Timing
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend, validate_result
from src.stage3.unet import annotations as db
from src.work_orders import load_cases, reference_counts

OUT = ROOT/'outputs/stage3/unet/s2_screw_refinement'
SETTINGS = ROOT/'config/improvements/s2_screw_refinement.json'
PREVIOUS = ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
ORACLE = ROOT/'results/stage3/geometry_oracle/20261130-224428-1c3ef98f'
DIMENSIONS = ('underhead_length', 'thread_major_diameter')


def start():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    settings = load(SETTINGS)
    unet = load(UNET_SETTINGS)
    path = ROOT/unet['checkpoint']
    assert sha(path) == unet['checkpoint_sha256']
    hashes = protect(path)
    backend = load_backend('real', 'baseline3', load(ROOT/'config/p07.json'))
    return ScrewStudy(backend.native, path, unet), settings, hashes


def diagnostics(run, mode):
    return {r['image_id']: r['result'] for r in load(run/mode/'predictions/diagnostics.json')['images']}


def select_failure_targets():
    targets = defaultdict(dict)
    for r in load(PREVIOUS/'transition_evidence.json'):
        if r['mode'] != 'E1' or r['truth'] != 'PASS' or r['e0'] == r['candidate']:
            continue
        for item in r['size_changes']:
            if item['cid'] in SCREWS and set(item['new_dimensions']) & set(DIMENSIONS):
                targets[r['image_id']][item['detection_id']] = item
    assert len(targets) == 12
    return targets


def manual_oracle():
    """Read previously matched polygons and immutable original-pixel references."""
    rows = read_csv(ORACLE/'annotation_inventory.csv')
    lookup = {(r['image_id'], r['target_id']): r for r in rows}
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['image_id']].append(r)
    references = {}
    originals = {}
    for row in read_csv(ORACLE/'oracle_measurements.csv'):
        if not row['target_id'].startswith('S') or row['manual_measurement_status'] != 'MEASURED_CANDIDATE':
            continue
        name, target = row['image_id'], row['target_id']
        item = lookup[(name, target)]
        returned = ROOT/item['returned_labelme']
        assert returned.resolve().parent == ROOT/'geometry_oracle_15JSON'
        originals[str(returned.relative_to(ROOT))] = sha(returned)
        ann = load(returned)
        rects = [s for s in ann['shapes'] if s['shape_type'] == 'rectangle']
        contours = {}
        for shape in ann['shapes']:
            if shape['shape_type'] != 'polygon':
                continue
            ident, label, _, points = associate(shape, grouped[name], rects,
                                                [ann['imageWidth'], ann['imageHeight']])
            if ident == target:
                contours[label] = points.tolist()
        assert set(contours) == {'screw_outer', 'screw_shaft'}
        references[(name, int(item['detector_id']))] = dict(
            source='P03_ORACLE_POLYGON', object_id=target, polygons=contours,
            dimensions=json.loads(row['projected_manual_dimensions']), class_id=int(item['class_id']))
    return references, originals


def measurements_px(m):
    return {k: d['pixels'] for k, d in (m or {}).get('dimensions', {}).items() if k in DIMENSIONS}


def write_image(path, image):
    ok, buffer = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f'Could not encode {path}')
    buffer.tofile(str(path))


def draw_case(out, frame, subject, manual, methods):
    roi, outer, shaft = subject.masks
    origin = np.array([roi.left, roi.top])
    crop = frame[roi.top:roi.top+roi.height, roi.left:roi.left+roi.width].copy()
    write_image(out/'original_roi.png', crop)
    write_image(out/'screw_outer.png', outer*255)
    write_image(out/'screw_shaft.png', shaft*255)
    # Use the actual rectangle and visible outlines in the same original-pixel crop.
    corners = np.rint(np.array([subject.detection[k] for k in BOX]).reshape(2,2)-origin).astype(int)
    cv2.rectangle(crop, tuple(corners[0]), tuple(corners[1]), (235,160,20), 3)
    for mask, color in ((outer,(170,190,245)),(shaft,(20,155,250))):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, contours, -1, color, 2)
    if manual:
        for polygon in manual['polygons'].values():
            cv2.polylines(crop, [np.rint(np.asarray(polygon)-origin).astype(np.int32)], True, (90,240,50), 2)
    for _, (m, offset, color) in methods.items():
        for dim in (m or {}).get('dimensions', {}).values():
            if 'line_xy_original' in dim:
                line = np.asarray(dim['line_xy_original'])-origin
            else:
                line = np.asarray(dim['line_xy'])+offset
            a,b = np.rint(line).astype(int)
            cv2.line(crop, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
            cv2.circle(crop, tuple(a), 5, color, -1)
            cv2.circle(crop, tuple(b), 5, color, -1)
    write_image(out/'measurement_overlay.png', crop)


def audit(study, settings, out, refined=False):
    """Reuse the prior YOLO detections. No new Val80 benchmark is run here."""
    targets = select_failure_targets()
    refs, _ = manual_oracle()
    baseline = diagnostics(PREVIOUS, 'E0')
    s1 = diagnostics(PREVIOUS, 'E1')
    published = {r['image_id']: r for r in load(PREVIOUS/'frozen_yolo.json')}
    collected = []
    for name, indexes in targets.items():
        path = VAL/'images'/name
        frame = load_image_bgr(str(path))
        old = {o['detection_id']: o['size_evidence'].get('measurement', {}) for o in baseline[name]['objects']}
        draws = [o for o in published[name]['objects'] if o['detection_id'] in indexes]
        subjects = study.subjects(frame, draws, old, Timing())
        for subject in subjects:
            i = subject.detection['detection_id']
            s1_size = next(o['size_evidence'] for o in s1[name]['objects'] if o['detection_id'] == i)
            direct = subject.direct.measurement
            assert all(abs(p-measurements_px(s1_size.get('measurement'))[k]) < .03
                       for k, p in measurements_px(direct).items())
            collected.append(case_record(out, path, frame, subject, refs.get((name,i)), study, settings, refined,
                                         dict(E0=baseline[name]['status'], E1=s1[name]['status'], cause=indexes[i])))
    dataset = ROOT/db.CURRENT_DATASET
    val_rows = load_rows(dataset, db.dataset_split(dataset), 'val')
    row, = (r for r in val_rows if r['instance_id'] == 'E03.jpg#5')
    path = ROOT/row['original_image_path']
    assert path.resolve().parent == (VAL.parent/'train/images').resolve()
    frame = load_image_bgr(str(path))
    match = load(SEGMENTATION_RUN/'frozen_yolo.json')['matching'][row['instance_id']]
    found = dict(zip(BOX, match['box']), detection_id=match['detection_id'], class_id=0, score=match['score'])
    subject, = study.subjects(frame, [found], {}, Timing())
    oracle, _ = measure(np.asarray(row['polygons']['screw_outer']), np.asarray(row['polygons']['screw_shaft']),
                        study.native.calibration['px_per_mm'], False, {})
    manual = dict(source='P03_DATASET_V002_VAL_POLYGON', object_id=row['instance_id'],
                  polygons=row['polygons'], dimensions=oracle['dimensions'])
    collected.append(case_record(out, path, frame, subject, manual, study, settings, refined,
                                 dict(E0='DETECTOR_ID0', E1='DETECTOR_ID0', cause='DIRECT_SCREW_DIAGNOSTIC_ONLY')))
    save(out/'cases.json', collected)
    print('Failure evidence:', len(collected), 'instances in', len(targets)+1, 'images', flush=True)


def case_record(out, path, frame, subject, manual, study, settings, tuned, origin):
    i = subject.detection['detection_id']
    target = out/f'{path.stem}_det{i}'
    target.mkdir(parents=True)
    direct = subject.direct.measurement
    refined, trace = subject.refined(frame, study.native.calibration['px_per_mm'], settings) if tuned else (None, {})
    roi = subject.masks[0]
    methods = {'S0': (subject.frozen, [0,0], (235,155,30)),
               'S1': (direct, [0,0], (20,170,245)),
               'S2': (refined, [0,0], (190,80,235))}
    if manual:
        methods['manual'] = ({'dimensions': manual['dimensions']}, [-roi.left,-roi.top], (90,240,50))
    draw_case(target, frame, subject, manual, methods)
    data = dict(image=path.relative_to(ROOT).as_posix(), image_sha256=sha(path), roi=vars(roi),
                detection=subject.detection, source=origin, S0=subject.frozen, S1=direct, S2=refined, S2_trace=trace,
                manual=manual, polygon_status='AVAILABLE' if manual else 'NO_PAIRED_MANUAL_POLYGON')
    ppcm = study.native.calibration['px_per_mm']
    if direct and ppcm[0] == ppcm[1]:
        stats = direct['diagnostics']
        data['S1_cross_sections_px'] = [
            dict(axial=float(u*ppcm[0]), width=float(w*ppcm[0])) for u,w in
            zip(stats['axial_positions_mm'], stats['diameters_mm'], strict=True)]
    save(target/'measurement.json', data)
    return data


def development(study, settings, out):
    """Use annotated development instances for a finite first check."""
    data = ROOT/db.CURRENT_DATASET
    records = load_rows(data, db.dataset_split(data), 'train')
    rows_by_family = defaultdict(list)
    for row in records:
        if row['class_id'] in SCREWS:
            rows_by_family[row['family']].append(row)
    selected = [r for items in rows_by_family.values()
                for r in items[::max(1,len(items)//10)][:10]]
    scale = study.native.calibration['px_per_mm']
    evidence = []
    for row in selected:
        obj = dict(zip(BOX, row['bbox']), class_id=row['class_id'], detection_id=0)
        frame = load_image_bgr(str(ROOT/row['original_image_path']))
        subject, = study.subjects(frame, [obj], {}, Timing())
        manual, _ = measure(np.asarray(row['polygons']['screw_outer']), np.asarray(row['polygons']['screw_shaft']),
                            scale, False, {})
        refined, trace = subject.refined(frame, scale, settings)
        evidence.append(dict(id=row['instance_id'], class_id=row['class_id'], manual=manual,
                             S1=subject.direct.measurement, S2=refined, trace=trace))
    save(out/'development.json', evidence)
    okay = [x for x in evidence if x['S2']['status'] == 'MEASURED_CANDIDATE']
    failures = Counter(x['S2']['reason'] for x in evidence if x not in okay)
    print('Development accepted', len(okay), '/', len(evidence), dict(failures), flush=True)
    for k in DIMENSIONS:
        valid = [d for d in okay if k in measurements_px(d['manual'])]
        for m in ('S1','S2'):
            err = [abs(measurements_px(r[m])[k]-measurements_px(r['manual'])[k]) for r in valid]
            if err:
                print(k, m, len(err), 'paired MAE', np.mean(err), flush=True)


def timed_pipeline(study, frame, counts, settings, reverse):
    detector = study.native.detector
    detector.synchronize()
    start = perf_counter()
    raw = detector.infer(frame, counts)
    detector.synchronize()
    detector_s = perf_counter()-start
    reference_timing = Timing()
    start = perf_counter()
    ref, baseline = study.reference(frame, raw, counts, reference_timing)
    validate_result(ref, 'baseline3', frame.shape)
    reference_s = perf_counter()-start
    bundle = {'S0': (ref, {}, timing_row(detector_s, reference_s, reference_timing, 0., Timing()))}
    for mode in (('S2','S1') if reverse else ('S1','S2')):
        timer = Timing()
        start = perf_counter()
        if mode == 'S1':
            result, events = study.variant('E1', frame, raw, counts, ref, baseline, timer)
        else:
            result, events = study.variant_s2(frame, raw, counts, ref, baseline, timer, settings)
        validate_result(result, 'baseline3', frame.shape)
        detector.synchronize()
        duration = perf_counter()-start
        validate_pair(raw, ref, result, counts)
        bundle[mode] = (result, events, timing_row(detector_s, reference_s, reference_timing, duration, timer))
    return raw, bundle


def score_geometry(out, runs, cases, references):
    output = []
    cohorts = defaultdict(list)
    for i, case in enumerate(cases):
        name = case['image_id']
        s = {mode: {o['detection_id']:o for o in rows[i][0]['objects']} for mode,rows in runs.items()}
        for (image, idx), manual in references.items():
            if image != name or manual['class_id'] not in SCREWS:
                continue
            assert s['S0'][idx]['detector_class_id'] == manual['class_id']
            # Score final measurement statuses, with the same targets for common MAE.
            for key in DIMENSIONS:
                true = manual['dimensions'][key]['pixels']
                values = {}
                for mode in runs:
                    m = s[mode][idx]['size_evidence'].get('measurement', {})
                    values[mode] = measurements_px(m).get(key) if m.get('status') == 'MEASURED_CANDIDATE' else None
                for mode,value in values.items():
                    output.append(dict(image_id=name, detection_id=idx, target=manual['object_id'],
                        dimension=key, mode=mode, manual_px=true, predicted_px=value,
                        signed_error_px=value-true if value is not None else None))
                    if value is not None:
                        cohorts[(key,mode,'available')].append(abs(value-true))
                        if all(v is not None for v in values.values()):
                            cohorts[(key,mode,'common')].append(abs(value-true))
    write_csv(out/'manual_pixel_errors.csv', output)
    return {key: {mode: {scope: dict(n=len(err), mae_px=float(np.mean(err)) if err else None)
                        for scope in ('available','common') for err in [cohorts[(key,mode,scope)]]}
                  for mode in runs} for key in DIMENSIONS}


def benchmark(study, settings, out, protected):
    cases = load_cases(ORDERS)
    assert len(cases) == 80 and all(c['expected_counts'] == reference_counts() for c in cases)
    scopes = ('S0','S1','S2')
    results = {mode: [] for mode in scopes}
    snapshots = []
    references, oracle_hash = manual_oracle()
    for i, case in enumerate(cases[:3]+cases):
        name, counts = case['image_id'], case['expected_counts']
        path = (VAL/'images'/name).resolve()
        assert path.parent == (VAL/'images').resolve()
        frame = load_image_bgr(str(path))
        raw, bundle = timed_pipeline(study, frame, counts, settings, i%2==0)
        if i < 3:
            print('Warmup', name, flush=True)
            continue
        snapshots.append(dict(image_id=name, objects=raw['objects'], raw_counts=raw['counts']))
        for mode in scopes:
            results[mode].append(bundle[mode])
        print(i-2, name, *(bundle[m][0]['status'] for m in scopes), flush=True)
    frozen_snapshot = load(PREVIOUS/'frozen_yolo.json')
    assert snapshots == frozen_snapshot, 'Shared fresh YOLO changed compared to E0/E1 run'
    save(out/'frozen_yolo.json', snapshots)
    for mode in scopes:
        export(out/mode/'predictions', cases, results[mode], dict(model='baseline3', variant=mode))
    parity = {}
    for mode, prior in [('S0','E0'),('S1','E1')]:
        parity[mode] = all(read_csv(out/mode/'predictions'/f)==read_csv(PREVIOUS/prior/'predictions'/f)
                           for f in ('images.csv','objects.csv','counts.csv'))
    assert all(parity.values()), parity
    summary = {mode:summarize_results(out, mode) for mode in scopes}
    quality = {}
    for mode, records in results.items():
        count = Counter()
        for i, (result, trace, timing) in enumerate(records):
            locks = {o['detection_id'] for o in results['S0'][i][0]['objects'] if o['class_id'] == 0}
            for obj in result['objects']:
                if obj['detector_class_id'] in SCREWS and obj['detection_id'] not in locks:
                    m = obj['size_evidence'].get('measurement', {})
                    count['eligible']+=1
                    count['measured']+=int(m.get('status')=='MEASURED_CANDIDATE')
            for event in trace.get('events', []):
                if mode == 'S2' and event['reason']:
                    count[event['reason']]+=1
                if mode == 'S1' and event['size']=='APPLIED':
                    count['direct_applied']+=1
        quality[mode] = dict(count)
    truth = {r['image_id']:r['ground_truth_label'] for r in read_csv(TRUTH_IMAGES)}
    changes = []
    for i, case in enumerate(cases):
        name = case['image_id']
        row = dict(image_id=name, truth=truth[name], **{m:results[m][i][0]['status'] for m in scopes})
        for m in scopes:
            diag = results[m][i][0]['inspection']
            row[m+'_reasons'] = ' | '.join(diag['decision_failure_reasons']+diag['decision_review_reasons'])
        changes.append(row)
    write_csv(out/'paired_decisions.csv', changes)
    checkpoint = ROOT/load(UNET_SETTINGS)['checkpoint']
    assert protect(checkpoint) == protected
    assert all(sha(ROOT/name)==h for name,h in oracle_hash.items())
    save(out/'summary.json',dict(modes=summary, quality=quality, historical_parity=parity,
        geometry=score_geometry(out,results,cases,references), reserved='NOT_ACCESSED', physical_mae='NOT_AVAILABLE'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('audit','development','validation','diagnostic'))
    p.add_argument('--run-dir',type=Path)
    args = p.parse_args()
    study, settings, hashes = start()
    if args.phase == 'diagnostic':
        if not args.run_dir or not (args.run_dir/'summary.json').is_file() or not args.run_dir.resolve().is_relative_to(OUT):
            p.error('Use a completed S2 validation run')
        out = args.run_dir/'refined_diagnostics'
    else:
        out = OUT/(args.phase+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    code_hashes = {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    save(out/'protocol.json',dict(settings=settings, config_sha256=sha(SETTINGS), code_sha256=code_hashes,
        protected_sha256=hashes,
        phase=args.phase, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        timing='3 warmups, shared measured YOLO and frozen v2 reference, timed incremental candidates with CUDA sync',
        command=sys.argv))
    if args.phase in ('audit','diagnostic'):
        audit(study,settings,out,args.phase=='diagnostic')
    elif args.phase == 'development':
        development(study,settings,out)
    else:
        benchmark(study,settings,out,hashes)
    assert {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))} == code_hashes


if __name__ == '__main__':
    main()
