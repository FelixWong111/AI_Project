"""Replay the frozen aperture Oracle, develop on allowed data, then compare Val80 once."""
import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE.parent / 'residual_explanation/scripts')]

import cv2
import numpy as np
import torch

from development_gate import H3, annotate_natural, hardware, input_pairs, load, protect, read_csv, save, sha, table
from development import dev_path
from recovery import execute, targets
from residual import BOX, box_plane, plane, update_verdict
from run_replay import Masks, Native, QC, bind, previous, print_image, variant
from semantic import compensation, exclusion, interior, judge, local_photometry, sites
from src.models.baseline1.features import load_image_bgr
from src.models.baseline3.inference import _observations
from src.p07_bridge import validate_result
from src.stage3.unet.metrics import measure_mask
from src.work_orders import load_cases, reference_counts
from scripts.stage3.unet.evaluate_system_ablation import ORDERS, VAL, validate_pair
from inner_hole import rasterize

PRIOR = HERE.parent / 'residual_explanation/results/residual-20261206'
TRAIN = ROOT / 'datasets/mechanical_components_v2/public/train'
SPECIAL = ROOT / 'datasets/mechanical_components_v2/size_special'
MODES = ('A', 'B', 'C1', 'C2', 'C3', 'Oracle')


def record_scores(result):
    inspection = result['inspection']
    fg = inspection['foreground']
    return dict(final=result['status'], foreground_clear=fg['counts_complete'],
                foreground_reason=fg['reason'], reasons=' | '.join(inspection['decision_review_reasons']),
                failures=' | '.join(inspection['decision_failure_reasons']),
                support_failures=' | '.join(s.strip() for s in fg['reason'].split(';')
                                            if 'SUPPORT' in s or 'OVERLAP' in s))


def native_limits(native):
    params = native.foreground.config['parameters']
    return params['minimum_area'], params['difference_threshold']


def gray_mask(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE) != 0


def manual_polygon(name, shape, width, height):
    doc = load(ROOT / 'geometry_oracle_15JSON' / Path(name).with_suffix('.json').name)
    assert doc['imagePath'] == name and (doc['imageWidth'], doc['imageHeight']) == (width, height)
    scale = np.array(shape[::-1]) / [width, height]
    output = []
    for label in ('washer_outer', 'washer_inner'):
        points, = (x['points'] for x in doc['shapes'] if x['label'] == label and x['shape_type'] == 'polygon')
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(points) * scale).astype(np.int32)], 1)
        output.append(mask.astype(bool))
    return output


def areas(residual):
    return sorted(cv2.connectedComponentsWithStats(residual.astype(np.uint8), connectivity=8)[2][1:, 4].tolist(),
                  reverse=True)


def overlay(dest, folder, residual, removed, hole):
    img = load_image_bgr(str(folder / 'original_rgb.jpg'))
    img = cv2.resize(img, residual.shape[::-1], interpolation=cv2.INTER_AREA)
    panels = []
    for a, b in ((residual, np.zeros_like(removed)), (residual & ~removed, removed)):
        view = img.copy()
        cs, _ = cv2.findContours(hole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, cs, -1, (255, 215, 50), 1)
        view[a] = (40, 45, 245)
        view[b] = (30, 215, 105)
        x, y, w, h = cv2.boundingRect((hole | residual).astype(np.uint8))
        panels.append(view[max(0, y - 15):y + h + 15, max(0, x - 15):x + w + 15])
    print_image(dest, np.hstack(panels))


def oracle(run, native):
    size, _ = native_limits(native)
    trace = {r['image_id']: r for r in load(PRIOR / 'val80/trace.json')
             if r['variant'] == 'B' and r['final'] == 'REVIEW' and r['takeover']}
    originals = {r['image_id']: r['result'] for r in load(previous.PRIOR / 'E0/predictions/diagnostics.json')['images']}
    out = run / 'diagnostics'
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, prior in trace.items():
        folder = PRIOR / 'diagnostics' / Path(name).stem
        meta = load(folder / 'provenance.json')
        digest = sha(folder / 'original_rgb.jpg')
        assert digest == meta['original_sha256']
        original = gray_mask(folder / 'frozen_v2_residual_mask.png')
        residual = gray_mask(folder / 'original_residual_mask.png')
        assert int(residual.sum()) == prior['residual_remaining']
        h, w = load_image_bgr(str(folder / 'original_rgb.jpg')).shape[:2]
        _, hole = manual_polygon(name, residual.shape, w, h)
        lineage = cv2.connectedComponentsWithStats(original.astype(np.uint8), connectivity=8)
        result = deepcopy(originals[name])
        assert result['status'] == 'REVIEW' and not result['inspection']['decision_failure_reasons']
        inspection = result['inspection']
        inspection['review_reasons'] = prior['reasons']
        inspection['foreground'].update(reason=prior['foreground_reason'], counts_complete=prior['foreground_clear'])
        result = update_verdict(native, result, residual, lineage, size)
        assert result['status'] == prior['final']
        assert result['inspection']['decision_review_reasons'] == prior['reasons']
        assert result['inspection']['foreground']['counts_complete'] == prior['foreground_clear']
        checked, remaining, removed = judge(native, result, residual, hole, lineage, size)
        components = areas(remaining)
        take = [x for x in prior['events'] if x.get('selection') == 'C5_ORIGINAL_BANDS']
        rows.append(dict(image_id=name, sha256=digest, H3=result['status'], v2_pixels=int(original.sum()),
                         original_pixels=int(residual.sum()), excluded_pixels=int(removed.sum()),
                         remaining_pixels=int(remaining.sum()), max_component=max(components, default=0),
                         h3_components=areas(residual), retained_components=components,
                         H3_reason=' | '.join(prior['reasons']), C5_accepted=len(take) == 1,
                         original_support=result['inspection']['foreground']['measured_shape_support'],
                         Oracle=checked['status'], **record_scores(checked)))
        overlay(out / f'{Path(name).stem}_oracle.png', folder, residual, removed, hole)
    assert len(rows) == 4
    table(run / 'oracle.csv', rows)
    print('Oracle:', [(r['image_id'], r['Oracle'], r['excluded_pixels']) for r in rows], flush=True)


def session(study, frame, raw, counts, cfg, h3, *, check_cache=False):
    native = Native(study.native, frame, raw)
    start = perf_counter()
    a, capture_a, legacy, native_times = execute(native, frame, raw, counts)
    base_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    masks = Masks(study, frame, targets(raw, a, legacy, 'B'))
    (b, capture_b, events, chosen, times), saved = variant(masks, study, frame, raw, counts, a, legacy,
                                                          capture_a, cfg, h3, True, True)
    fresh = (perf_counter() - start) * 1000
    cached, cached_fg = fresh, 0.
    if saved and check_cache:
        start = perf_counter()
        reuse = Native(study.native, frame, raw, native.foreground.record)
        same, cap, _, phase = execute(reuse, *saved['args'][1:], **saved['kwargs'])
        cached = max(0., fresh - saved['wall_ms'] + (perf_counter() - start) * 1000)
        cached_fg = phase['original_foreground_ms']
        assert same == b and np.array_equal(cap.mask, capture_b.mask) and np.array_equal(cap.residual, capture_b.residual)
    qualified = []
    if a['status'] == b['status'] == 'REVIEW' and not b['non_catalogue_count'] and not any(b['difference'].values()):
        for event in events:
            if event.get('selection') == 'C5_ORIGINAL_BANDS' and event.get('class_id') == 5:
                key = event['detection_id']
                target = next(x for x in raw['objects'] if x['detection_id'] == key)
                qualified.append((target, chosen[key][0]))
    elapsed = dict(base_ms=base_ms, H3_aux_ms=fresh, H3_cached_aux_ms=cached, cached_fg_ms=cached_fg,
                   foreground_rerun_ms=times['foreground_rerun_ms'], **native_times)
    return a, b, capture_a, capture_b, events, qualified, elapsed


def candidates(native, frame, raw, session_rows, design):
    a, b, ca, cb, events, qualified, elapsed = session_rows
    minimum, threshold = native_limits(native)
    residual = cb.residual.astype(bool) if cb.residual is not None else None
    output = {}
    for mode in ('P1', 'P2', 'P3'):
        result, left, removed_n, ms = b, residual, 0, 0.
        if residual is not None and residual.any() and qualified:
            start = perf_counter()
            excluded = np.zeros_like(residual)
            for target, masks in qualified:
                region = sites(residual.shape, frame.shape[:2], target, raw['objects'], masks)
                if region is None:
                    continue
                hole, owner, neighbor = region
                photo = None
                if mode == 'P3':
                    photo = local_photometry(native.foreground, frame, b['inspection']['foreground'],
                                              cb.mask.astype(bool), owner, neighbor, threshold)
                excluded |= exclusion(mode, hole, design['radius'], photo, design['strategy'], threshold)
            result, left, removed = judge(native, b, residual, excluded, ca.components, minimum)
            ms = (perf_counter() - start) * 1000
            removed_n = int(removed.sum())
            assert np.array_equal(residual, left | removed) and not np.any(left & removed)
            assert result['objects'] == b['objects']
            assert result['inspection']['foreground']['measured_shape_support'] == b['inspection']['foreground']['measured_shape_support']
        output[mode] = (result, left, removed_n, ms)
    return output


def observations(objects, frame):
    return _observations([[o[k] for k in (*BOX, 'score', 'class_id')] for o in objects], *frame.shape[1::-1])


def paired(study):
    """Compare apertures on previously grouped polygons and native photometry."""
    records, missing = [], []
    minimum, threshold = native_limits(study.native)
    for row, peers, match in input_pairs():
        key = dict(image_id=row['image_id'], instance_id=row['instance_id'], group=row['group'],
                   partition=row['partition'], class_id=row['class_id'])
        if match is None:
            missing.append(key | dict(reason='NO_YOLO_MATCH'))
            continue
        obj, _ = match
        frame = load_image_bgr(str(dev_path(row)))
        raw = observations(peers, frame)
        a, cap, _, _ = execute(study.native, frame, raw, reference_counts())
        mask = Masks(study, frame, [obj | {'class_id': 5}])
        mask.high = True
        roi, outer, hole = mask.predict_masks(frame, [obj | {'class_id': 5}], None)[0]
        target = sites(cap.mask.shape, frame.shape[:2], obj, raw['objects'], (roi, outer, hole))
        ref = tuple(plane(z, roi, cap.mask.shape, frame.shape[:2]) for z in rasterize(row, roi))
        valid = target is not None
        pred = plane(hole, roi, cap.mask.shape, frame.shape[:2])
        photo = None
        if valid:
            photo = local_photometry(study.native.foreground, frame, a['inspection']['foreground'],
                                      cap.mask.astype(bool), *target[1:], threshold)
        if not ref[1].any():
            missing.append(key | dict(reason='EMPTY_REFERENCE_APERTURE'))
            continue
        observed = cap.mask.astype(bool)
        # These support-independent fg/hole intersections measure spatial risk
        # even when native geometry already explained the foreground.
        metal = ref[0] & ~ref[1]
        truth_n = int((observed & ref[1]).sum())
        for mode in ('P0', 'P1', 'P2_1', 'P2_2', 'P3_offset', 'P3_gain', 'Oracle'):
            if mode == 'Oracle':
                zone = ref[1]
            elif not valid or mode == 'P0':
                zone = np.zeros_like(pred)
            elif mode.startswith('P2'):
                zone = interior(pred, int(mode[-1]))
            else:
                zone = exclusion(mode.split('_')[0], pred, 1, photo, mode.split('_')[-1], threshold)
            order = measure_mask(zone, ref[1])
            # P3 valid reference: only scores photo error on the manual aperture;
            # those pixels never feed the offset/gain estimator.
            error, before, offset, gain = [None] * 4
            if photo is not None:
                tile, _, delta, offset, gain = photo
                if ref[1][tile].any():
                    before = float(np.median(np.abs(delta[ref[1][tile]])))
                    if mode.startswith('P3'):
                        error = float(np.median(np.abs(compensation(photo, mode.split('_')[-1])[ref[1][tile]])))
            scored = observed & zone
            records.append(key | dict(mode=mode, valid_site=valid, hole_iou=order['iou'], hole_dice=order['dice'],
                hole_pixels=int(ref[1].sum()), mask_outside_hole=int((zone & ~ref[1]).sum()),
                mask_on_metal=int((zone & metal).sum()), oracle_fg_pixels=truth_n,
                excluded_fg_pixels=int(scored.sum()), correctly_excluded=int((scored & ref[1]).sum()),
                excluded_metal_pixels=int((scored & metal).sum()), erroneous_fg_pixels=int((scored & ~ref[1]).sum()),
                signed_offset=offset, gain=gain, median_abs_before=before, median_abs_compensated=error))
    return records, missing


def fit_design(rows):
    fit = [r for r in rows if r['partition'] == 'fit' and r['class_id'] == 5 and r['valid_site']]
    assert len({r['group'] for r in fit}) >= 3

    def average(mode, fn):
        groups = defaultdict(list)
        for r in fit:
            if r['mode'] == mode:
                v = fn(r)
                if v is not None:
                    groups[r['group']].append(v)
        return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None

    radii = {r: dict(metal=average(f'P2_{r}', lambda x: x['mask_on_metal'] / x['hole_pixels']),
                    dice=average(f'P2_{r}', lambda x: x['hole_dice'])) for r in (1, 2)}
    # Prefer the smaller amount of erosion on equal metal intrusion.
    radius = min(radii, key=lambda r: (radii[r]['metal'], -radii[r]['dice'], r))
    photo = {k: average('P3_' + k, lambda row: None if row['median_abs_compensated'] is None else
                       row['median_abs_compensated'] - row['median_abs_before']) for k in ('offset', 'gain')}
    strategy = min(photo, key=lambda k: float('inf') if photo[k] is None else photo[k])
    return dict(radius=radius, strategy=strategy, erosion_fit=radii, photometry_fit=photo,
                fit_group_count=len({r['group'] for r in fit}))


def public_development():
    gt = defaultdict(list)
    for r in read_csv(TRAIN / 'ground_truth_objects.csv'):
        if r['ignore'] != '1':
            gt[r['image_id']].append(r)
    history = {r['image_id']: r['result'] for r in load(ROOT / 'results/baseline3_v2_experiment/size_repair_v2/train_replay_cases.json')}
    groups = defaultdict(list)
    all_rows = {r['image_id']: r for r in read_csv(TRAIN / 'ground_truth_images.csv')}
    paired_names = {r['image_id'] for r, _, _ in input_pairs()}
    for name, row in sorted(all_rows.items()):
        if name in history and (int(row['flat_washer_count']) or name in paired_names):
            groups[(row['ground_truth_label'], row['scenario_type'], row['non_catalogue_type'])].append(name)
    # A limited audit uses a deterministic spread across recorded scene types,
    # plus each paired scene. No predictions are considered in this sampling.
    sample = paired_names.copy()
    for members in groups.values():
        sample.update(members[int(j)] for j in np.linspace(0, len(members) - 1, min(4, len(members))))
    selected = set()
    for name in sorted(sample & all_rows.keys() & history.keys()):
        row = all_rows[name]
        group = row['scene_group_id']
        if group in selected:
            continue
        selected.add(group)
        path = (ROOT / row['image_path']).resolve()
        assert path.parent == (TRAIN / 'images').resolve()
        objects = [{k: o[k] for k in (*BOX, 'score')} | {'class_id': o['detector_class_id']}
                   for o in history[name]['objects']]
        yield path, 'Train360', row['ground_truth_label'], group, reference_counts(), objects, gt[name]


def special_development():
    # This prior audit already grouped cross-near photos and quarantined overlap.
    evidence = HERE.parent / 'washer_interval_optimization/results/scene_audit.csv'
    allowed = {r['image_id']: r for r in read_csv(evidence) if r['partition'] != 'quarantine'
               and r['source_split'] in ('development', 'retained_scene_validation')}
    for r in read_csv(SPECIAL / 'manifest.csv'):
        old = allowed.get(r['image_id'])
        if old is None:
            continue
        path = (ROOT / r['image_path']).resolve()
        dirs = {'development': 'development', 'retained_scene_validation': 'regression_used'}
        assert path.parent == (SPECIAL / dirs[r['experiment_split']]).resolve()
        assert sha(path) == r['derived_sha256']
        order = dict.fromkeys('12345', 0) | {'5': 1}
        objects = ast.literal_eval(r['detector_objects']) if r['detector_objects'] else []
        yield path, 'Size-' + r['experiment_split'], 'PASS' if old['truth_id'] == '5' else 'FAIL', \
            old['scene_component'], order, objects, []


def system_development(study, design):
    cfg, h3 = load(QC), load(H3 / 'freeze.json')
    rows, seen = [], set()
    for make_use in (public_development, special_development):
        for path, source, truth, scene, counts, objects, gt in make_use():
            # Record every audited frame; only exact duplicates across the allowlist are skipped.
            digest = sha(path)
            if digest in seen:
                continue
            seen.add(digest)
            frame = load_image_bgr(str(path))
            raw = observations(objects, frame)
            s = session(study, frame, raw, counts, cfg, h3)
            a, b, ca, cb, events, qualified, _ = s
            natural = annotate_natural(raw, path.name, {path.name: gt})
            candidates_rows = candidates(study.native, frame, raw, s, design)
            modes = {'v2': (a, ca.residual, 0, 0.), 'P0': (b, cb.residual, 0, 0.)} | candidates_rows
            for mode, (result, residual, removed, _) in modes.items():
                assert a['status'] == 'REVIEW' or result['status'] == a['status']
                rows.append(dict(image_id=path.name, source=source, scene_group=scene, truth=truth,
                                 mode=mode, trained_detector_snapshot=True, qualified=len(qualified),
                                 natural_extra_or_id0_boxes=len(natural), natural_unlocalized=sum(not x['localized'] for x in natural),
                                 id0_count=result['non_catalogue_count'], residual_pixels=int(residual.sum()) if residual is not None else '',
                                 excluded=removed, **record_scores(result)))
            if len(rows) % 100 == 0:
                print(f'Development: {len(rows) // 5}', flush=True)
    assert rows
    return rows


def protection_trials(native, design):
    """Controlled residual/geometry challenges, evaluated by the real judge."""
    minimum, threshold = native_limits(native)
    size = (100, 120)
    from types import SimpleNamespace
    roi = SimpleNamespace(top=0, left=0, height=size[0], width=size[1])
    u = np.zeros(size, np.uint8)
    cv2.circle(u, (55, 55), 22, 1, -1)
    outer = u.astype(bool)
    u[:] = 0
    cv2.circle(u, (55, 55), 10, 1, -1)
    hole = u.astype(bool)
    u[:] = 0
    u[51:59, 51:59] = 1
    core = u.astype(bool)
    outside = np.roll(core, 40, axis=1)
    target = dict(xmin=27, ymin=27, xmax=82, ymax=82, detection_id=0, class_id=5)
    peer = dict(xmin=50, ymin=50, xmax=73, ymax=72, detection_id=1, class_id=1)
    order = dict.fromkeys('12345', 0) | {'5': 1}
    # Use corrected G01=150 and verified surrounding background offset +3.
    ref = np.full(size, 150., np.float32)
    scopes = [('NORMAL_HOLE_LIGHT_SHIFT', core, hole, [], None, threshold + 1),
              ('SHIFTED_HOLE', core, np.roll(hole, 25, axis=1), [], None, threshold + 20),
              ('OVERSIZED_HOLE', core, outer | outside, [], None, threshold + 20),
              ('PEER_IN_APERTURE', core, hole, [peer], None, threshold + 20),
              ('DETECTED_ID0', core, hole, [], 'ID0', threshold + 20),
              ('DETECTED_EXTRA', core, hole, [], 'EXTRA', threshold + 20),
              ('INDEPENDENT_OUTSIDE_RESIDUAL', core | outside, hole, [], None, threshold + 1),
              ('MISSED_OBJECT_OUTSIDE_HOLE', outside, hole, [], None, threshold + 20),
              ('MISSED_OBJECT_STRONG_IN_HOLE', core, hole, [], None, threshold + 20),
              ('MISSED_OBJECT_NEAR_THRESHOLD_IN_HOLE', core, hole, [], None, threshold + 1),
              ('INDEPENDENT_FOREGROUND_SUPPORT', core, hole, [], 'SUPPORT', threshold + 1)]
    results = []
    for name, residual, pred, others, condition, delta in scopes:
        foreground = 'UNMATCHED_FOREGROUND' if condition != 'SUPPORT' else 'object 0: NO_FOREGROUND_SUPPORT; UNMATCHED_FOREGROUND'
        objects = [target] + ([peer | {'class_id': 0 if condition == 'ID0' else 1}] if condition in ('ID0','EXTRA') else [])
        base = native.rejudge(dict(objects=objects, inspection=dict(failure_reasons=[], review_reasons=[foreground],
            calibration_compatible=True, foreground=dict(reason=foreground, counts_complete=False, background_usable=True))), order)
        line = cv2.connectedComponentsWithStats(residual.astype(np.uint8), connectivity=8)
        p = sites(size, size, target, [target, *others], (roi, outer, pred))
        d = np.full(size, 3., np.float32)
        d[residual] = delta
        photo = (np.s_[:, :], ref, d, 3., 1.02)
        for mode in ('P0', 'P1', 'P2', 'P3'):
            zone = exclusion(mode, p[0], design['radius'], photo, design['strategy'], threshold) if p and mode != 'P0' else np.zeros_like(residual)
            if base['status'] == 'FAIL':
                zone = np.zeros_like(zone)  # frozen original rejects never enter the candidate
            end, _, removed = judge(native, base, residual, zone, line, minimum)
            results.append(dict(case=name, mode=mode, trusted_site=p is not None, before=base['status'],
                                after=end['status'], pixels_removed=int(removed.sum()), injected=bool('MISSED' in name),
                                review_reason=end['inspection']['foreground']['reason']))
    return results


def develop(run, study, checkpoint):
    assert (run / 'oracle.csv').exists() and not (run / 'freeze.json').exists()
    before = protect(checkpoint)
    paired_rows, missing = paired(study)
    design = fit_design(paired_rows)
    trials = protection_trials(study.native, design)
    table(run / 'development_polygons.csv', paired_rows)
    table(run / 'development_unmatched.csv', missing)
    table(run / 'controlled_protection.csv', trials)
    system = system_development(study, design)
    table(run / 'development_system.csv', system)
    assert before == protect(checkpoint)
    sources = (H3 / 'freeze.json', QC, HERE / 'semantic.py', Path(__file__).resolve(), run / 'oracle.csv',
               run / 'controlled_protection.csv', run / 'development_polygons.csv', run / 'development_system.csv')
    save(run / 'freeze.json', dict(design=design, protected=before,
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
        official_test_accessed=False, reserved_accessed=False, val_fitting=False))
    print('Frozen:', design, flush=True)


def fixed_frame(study, case, path, snapshots, history, tape, oracle_cache, design, cfg, h3, images):
    name, counts = case['image_id'], case['expected_counts']
    n = study.native
    frame = load_image_bgr(str(path))
    n.detector.synchronize()
    start = perf_counter()
    raw = n.detector.infer(frame, counts)
    n.detector.synchronize()
    yolo_ms = (perf_counter() - start) * 1000
    for x, y in zip(raw['objects'], snapshots[name], strict=True):
        assert (x['detection_id'], x['class_id']) == (y['detection_id'], y['class_id'])
        assert all(abs(x[k] - y[k]) <= 1e-5 for k in (*BOX, 'score'))
    s = session(study, frame, raw, counts, cfg, h3, check_cache=True)
    a, b, ca, cb, events, qualified, timing = s
    for mode, result, cap in [('A', a, ca), ('B', b, cb)]:
        ref = history[name, mode]
        assert result['status'] == ref['final'] and result['inspection']['decision_review_reasons'] == ref['reasons']
        assert int(cap.residual.sum()) == ref['residual_remaining']
    cand = candidates(n, frame, raw, s, design)
    residual = cb.residual.astype(bool)
    case_result = {
        'A': (a, ca.residual, 0, 0.), 'B': (b, residual, 0, 0.),
        **{c: cand[p] for c, p in [('C1', 'P1'), ('C2', 'P2'), ('C3', 'P3')]},
        'Oracle': (b, residual, 0, None),
    }
    if name in oracle_cache:
        assert sha(path) == oracle_cache[name]['sha256']
        folder = PRIOR / 'diagnostics' / path.stem
        _, hole = manual_polygon(name, residual.shape, frame.shape[1], frame.shape[0])
        minimum, _ = native_limits(n)
        checked, remaining, removed = judge(n, b, residual, hole, ca.components, minimum)
        assert checked['status'] == oracle_cache[name]['Oracle'] and int(removed.sum()) == int(oracle_cache[name]['excluded_pixels'])
        case_result['Oracle'] = (checked, remaining, int(removed.sum()), None)
        for mode in ('C1', 'C2', 'C3'):
            outcome = case_result[mode]
            overlay(images / f'{path.stem}_{mode}.png', folder, residual, residual & ~outcome[1], hole)
    rows = []
    for mode, (result, rem, excluded, extra) in case_result.items():
        validate_result(result, 'baseline3', frame.shape)
        validate_pair(raw, a, result, counts)
        if a['status'] in ('PASS', 'FAIL'):
            assert result == a
        assert result['counts'] == a['counts'] and result['objects'] == (a if mode == 'A' else b)['objects']
        assert b['status'] != 'PASS' or mode == 'A' or result['status'] == 'PASS'
        processing = yolo_ms + timing['base_ms']
        if mode == 'B':
            processing += timing['H3_aux_ms']
        if mode.startswith('C'):
            processing += timing['H3_cached_aux_ms'] + extra
        rows.append(dict(image_id=name, variant=mode, original=a['status'], H3=b['status'],
                         unet_attempts=0 if mode == 'A' else len(events),
                         actual_eligible_washers=len(qualified), non_catalogue_count=result['non_catalogue_count'],
                         excluded=excluded, residual_remaining=int(rem.sum()), semantic_ms=extra,
                         oracle_scope='MANUAL_REPLAY' if mode == 'Oracle' and name in oracle_cache else
                                      'UNCHANGED_H3' if mode == 'Oracle' else '',
                         processing_ms=None if mode == 'Oracle' else processing,
                         yolo_ms=yolo_ms, **timing, **record_scores(result)))
    tape.write(json.dumps(dict(image_id=name, rows=rows, events=events), ensure_ascii=False) + '\n')
    tape.flush()


def summarize_val(run, rows, prior, ids):
    out = run / 'val80'
    truth = {r['image_id']: r['ground_truth_label'] for r in read_csv(VAL / 'ground_truth_images.csv')}
    table(out / 'per_image_results.csv', [r | {'truth': truth[r['image_id']]} for r in rows])
    by_image = defaultdict(dict)
    for r in rows:
        by_image[r['image_id']][r['variant']] = r
    frozen_reviews = [r['image_id'] for r in read_csv(PRIOR / 'val80/original_reviews_and_recovery.csv')]
    assert len(frozen_reviews) == 15 and all(by_image[n]['A']['final'] == 'REVIEW' for n in frozen_reviews)
    table(out / 'all_original_reviews.csv', [dict(image_id=n, truth=truth[n], **{
        k + '_' + f: by_image[n][k][f] for k in MODES for f in ('final', 'reasons', 'excluded', 'residual_remaining',
                                                               'foreground_clear', 'support_failures')})
        for n in frozen_reviews])
    scored, times = [], []
    for mode in MODES:
        rx = [r for r in rows if r['variant'] == mode]
        assert len(rx) == len(truth) == 80
        ct = Counter((truth[r['image_id']], r['final']) for r in rx)
        good_pass, good_fail = ct['PASS', 'PASS'], ct['FAIL', 'FAIL']
        scored.append(dict(variant=mode, n=len(rx), accuracy=(good_pass + good_fail) / len(rx),
            correct_PASS=good_pass, correct_FAIL=good_fail, false_pass=ct['FAIL', 'PASS'], false_fail=ct['PASS', 'FAIL'],
            review=sum(r['final'] == 'REVIEW' for r in rx), ID0_rejected=ids[0], ID0_labelled=ids[1],
            recovery_vs_v2=sum(truth[r['image_id']] == r['final'] == 'PASS' and r['original'] == 'REVIEW' for r in rx),
            recovery_vs_H3=sum(truth[r['image_id']] == r['final'] == 'PASS' and r['H3'] == 'REVIEW' for r in rx),
            H3_recovery_lost=sum(r['H3'] == 'PASS' and r['original'] == 'REVIEW' and r['final'] != 'PASS' for r in rx),
            foreground_clear=sum(r['foreground_clear'] for r in rx), support_blocked=sum(bool(r['support_failures']) for r in rx),
            total_residual_excluded=sum(r['excluded'] for r in rx), total_residual_remaining=sum(r['residual_remaining'] for r in rx)))
        if mode == 'Oracle':
            continue
        configurations = [('system_all', [r['processing_ms'] for r in rx]),
                          ('system_v2_review', [r['processing_ms'] for r in rx if r['original'] == 'REVIEW']),
                          ('system_H3_triggered', [r['processing_ms'] for r in rx if r['unet_attempts']]),
                          ('semantic_only', [r['semantic_ms'] for r in rx if r['semantic_ms'] > 0.]),
                          ('foreground_fresh', [r['foreground_rerun_ms'] for r in rx if r['foreground_rerun_ms'] > 0.]),
                          ('foreground_cached', [r['cached_fg_ms'] for r in rx if r['cached_fg_ms'] > 0.]),
                          ('H3_aux_fresh', [r['H3_aux_ms'] for r in rx if r['unet_attempts']]),
                          ('H3_aux_cached', [r['H3_cached_aux_ms'] for r in rx if r['unet_attempts']])]
        for stage, values in configurations:
            if values:
                med, p95 = np.percentile(values, [50, 95], method='linear')
                times.append(dict(variant=mode, stage=stage, n=len(values), median_ms=med, p95_ms=p95))
    assert scored[0]['accuracy'] == .7875 and scored[1]['accuracy'] == .8375
    table(out / 'system_regression.csv', scored)
    table(out / 'latency_summary.csv', times)
    return scored


def val(run, study, checkpoint):
    frozen = load(run / 'freeze.json')
    assert all(sha(ROOT / name) == digest for name, digest in frozen['input_sha256'].items())
    assert protect(checkpoint) == frozen['protected']
    cfg, h3 = load(QC), load(H3 / 'freeze.json')
    assert h3['selected'] == 'H3' and h3['parameters']['H3'] == ['hi', .5, False]
    n = study.native
    snapshots = {r['image_id']: r['objects'] for r in load(previous.PRIOR / 'frozen_yolo.json')}
    original = {r['image_id']: r['result'] for r in load(previous.PRIOR / 'E0/predictions/diagnostics.json')['images']}
    oracle_cache = {r['image_id']: r for r in read_csv(run / 'oracle.csv')}
    prior = {(r['image_id'], r['variant']): r for r in load(PRIOR / 'val80/trace.json')}
    out = run / 'val80'
    out.mkdir(exist_ok=True)
    assert not (out / 'receipt.json').exists()
    trace = out / 'trace.jsonl'
    done = {json.loads(x)['image_id'] for x in trace.read_text(encoding='utf-8').splitlines()} if trace.exists() else set()
    for name in ('A001.jpg', 'A002.jpg'):
        frame = load_image_bgr(str(TRAIN / 'images' / name))
        raw = n.detector.infer(frame, reference_counts())
        Masks(study, frame, [next(o for o in raw['objects'] if o['class_id'] == 5)])
        execute(n, frame, raw, reference_counts())
    with trace.open('a', encoding='utf-8') as tape:
        for i, case in enumerate(load_cases(ORDERS), 1):
            if case['image_id'] in done:
                continue
            path = (VAL / 'images' / case['image_id']).resolve()
            assert path.parent == (VAL / 'images').resolve()
            fixed_frame(study, case, path, snapshots, prior, tape, oracle_cache, frozen['design'], cfg, h3,
                        run / 'diagnostics')
            if i % 10 == 0:
                print(f'Val80 {i}/80', flush=True)
    rows = [r for line in trace.read_text(encoding='utf-8').splitlines() for r in json.loads(line)['rows']]
    assert len(rows) == 80 * len(MODES)
    scores = summarize_val(run, rows, prior, previous.truth_id0(original))
    assert protect(checkpoint) == frozen['protected']
    save(out / 'receipt.json', dict(freeze_sha256=sha(run / 'freeze.json'), protected=True, exact_cached_foreground=True,
         protected_files=len(frozen['protected']), fresh_yolo_frames=len(snapshots), official_test='NOT_RUN', reserved='NOT_ACCESSED',
         decoded_frame_timing=True, benchmark_scope='offline', gpu=torch.cuda.get_device_name(),
         python=sys.version.split()[0], opencv=cv2.__version__, torch=torch.__version__,
         gpu_synchronized=True, percentile='numpy linear', val_fitting=False))
    print(scores, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('oracle', 'develop', 'val'))
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-', '').isalnum()
    run = HERE / 'results' / args.run_id
    study, checkpoint = hardware()
    if args.phase == 'oracle':
        oracle(run, study.native)
    elif args.phase == 'develop':
        develop(run, study, checkpoint)
    else:
        val(run, study, checkpoint)


if __name__ == '__main__':
    main()
