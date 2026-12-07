"""Audit, replay and score the locked Reserved90 comparison without fitting anything."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

from audit import (BASE, DATA, FROZEN, GT, H3, HERE, HISTORY, NAMES, ORDERS, PREVIOUS, QC, REFERENCE, ROOT,
                   SEALED, SEMANTIC, git, key, load, old_location, read_csv, reserved_images, save, sha,
                   validate_lock, write_csv)

sys.path.insert(0, str(SEMANTIC))

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from experiment import Masks, bind, candidates, execute, hardware, record_scores, session, validate_pair, validate_result, variant
from src.evaluator import iou
from src.models.baseline1.features import load_image_bgr
from src.work_orders import load_cases

BOX = ('xmin', 'ymin', 'xmax', 'ymax')
CLASSES = ('non_catalogue', 'long_screw', 'thick_screw', 'thin_screw', 'hex_nut', 'flat_washer')
PREDICTED = ('PASS', 'FAIL', 'REVIEW', 'ERROR')


def by_id(rows):
    result = {r['image_id']: r for r in rows}
    assert len(result) == len(rows)
    return result


def boxes(rows):
    result = defaultdict(list)
    for row in rows:
        result[row['image_id']].append(row)
    return result


def coordinates(row):
    return tuple(float(row[k]) for k in BOX)


def make_sheet(out, name, pairs):
    folder = out / 'audit_visuals'
    folder.mkdir(exist_ok=True)
    thumbs = {}

    def panel(path):
        if path not in thumbs:
            frame = load_image_bgr(str(ROOT / path))
            thumbs[path] = cv2.resize(frame, (220, 284), interpolation=cv2.INTER_AREA)
        return thumbs[path].copy()

    for i in range(0, len(pairs), 6):
        displays = []
        for p in pairs[i:i+6]:
            titles = (f"{Path(p['a']).name} / {p['distance']}", Path(p['b']).name)
            pair = []
            for title, k in zip(titles, ('a','b'), strict=True):
                img = cv2.copyMakeBorder(panel(p[k]), 23, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
                cv2.putText(img,title,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                pair.append(img)
            displays.append(np.hstack(pair))
        if len(displays) % 2:
            displays.append(np.zeros_like(displays[0]))
        img = np.vstack([np.hstack(displays[k:k+2]) for k in range(0,len(displays),2)])
        ok, encoded = cv2.imencode('.jpg', img)
        assert ok
        encoded.tofile(str(folder / f'{name}_{i//6+1:02}.jpg'))


def audit(out):
    lock = validate_lock(out)
    historical = load(FROZEN)
    paths = {p.name: p for p in reserved_images()}
    assert len(paths) == len(reserved_images())
    ledger = load(SEALED / 'audit/evaluation_state_20261126.json')['stage3']
    assert ledger['status'] == 'NOT_RUN' and not ledger['model_inference'] and not ledger['selection']
    assert not git('ls-files', 'data/sealed')
    for old, digest in historical['files'].items():
        assert sha(old_location(old)) == digest, old
    frozen_images = {old_location(p): v for p, v in historical['images'].items()}
    for path in paths.values():
        assert lock['data_hashes'][key(path)] == frozen_images[path]
    for condition in ('normal','crowded','edge'):
        name = f'stage3_{condition}'
        listed = {Path(p).name for p in (SEALED / f'splits/{name}.txt').read_text(encoding='utf-8-sig').splitlines() if p}
        assert listed == set(by_id(read_csv(SEALED / f'splits/{name}.csv')))
    image_truth = by_id(read_csv(GT / 'ground_truth_images.csv'))
    truth_old = {r['image_id']:r for r in read_csv(SEALED / 'ground_truth_images.csv') if r['image_id'] in paths}
    manifest = {r['image_id']:r for r in read_csv(SEALED / 'manifests/dataset_manifest.csv') if r['image_id'] in paths}
    split = by_id(read_csv(SEALED / 'splits/stage3_test.csv'))
    assert set(paths) == set(image_truth) == set(split) == set(manifest)
    assert truth_old == image_truth
    work_orders = by_id(load_cases(ORDERS))
    assert set(work_orders) == set(paths) and all(r['expected_counts'] == REFERENCE for r in work_orders.values())
    objects = boxes(read_csv(GT / 'ground_truth_objects.csv'))
    published = boxes([r for r in read_csv(SEALED / 'ground_truth_objects.csv') if r['image_id'] in paths])
    assert objects == published and set(objects) <= set(paths)
    inventory = load(SEALED / 'audit/image_inventory.json')
    by_sha = {r['sha256']: r for r in inventory}
    provenance = read_csv(DATA / 'manifests/provenance.csv')
    verified_provenance = []
    for r in provenance:
        path = ROOT / r['derived']
        assert sha(path) == r['derived_sha256'] and r['source_sha256'] in by_sha, path
        verified_provenance.append(by_sha[r['source_sha256']] | {'actual': key(path), 'kind':r['kind'], 'derived_sha':r['derived_sha256']})
    public_scenes = {r['scene_group_id'] for s in ('train','validation','stage2_test') for r in
                     read_csv(DATA / f'public/{s}/ground_truth_images.csv')}
    scenario, labels, types = Counter(), Counter(), Counter()
    exact, signatures = [], []
    rows = []
    for name, path in paths.items():
        gt, entry = image_truth[name], manifest[name]
        assert entry['scene_id'] == gt['scene_id'] and entry['scene_group_id'] == gt['scene_group_id'] == split[name]['scene_group_id']
        assert entry['scene_group_id'] not in public_scenes and gt['scene_id']
        assert gt['annotation_status'] in ('COMPLETE','CONFIRMED_EMPTY') and gt['evaluation_stage'] == 'stage3'
        assert gt['annotation_status'] == split[name]['annotation_status']
        assert old_location(gt['image_path']) == path and old_location(split[name]['image_path']) == path
        label_path = SEALED / 'yolo/labels/test' / path.with_suffix('.txt').name
        image_hash = lock['data_hashes'][key(path)]
        assert image_hash == entry['sha256'] and image_hash in by_sha
        original, original_annotation = ROOT / entry['source_image'], ROOT / entry['source_annotation']
        assert sha(original) == image_hash
        assert sha(original_annotation) == historical['annotations'][entry['source_annotation']]
        w, h = int(gt['width']), int(gt['height'])
        assert (by_sha[image_hash]['width'],by_sha[image_hash]['height']) == (w,h)
        assert (w,h) == tuple(lock['calibration']['frame_size'])
        active = [r for r in objects[name] if r['ignore'] == '0']
        assert len({r['object_id'] for r in objects[name]}) == len(objects[name])
        for r in objects[name]:
            x0,y0,x1,y1 = coordinates(r)
            assert r['class_id'] in '012345' and r['ignore'] in ('0','1') and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        native = Counter(r['class_id'] for r in active)
        assert all(native[str(i)] == int(gt[f'{c}_count']) for i,c in enumerate(CLASSES)), (name,native)
        actual = 'PASS' if not native['0'] and all(native[k] == v for k,v in REFERENCE.items()) else 'FAIL'
        assert actual == gt['ground_truth_label'] == gt['reference_label_all_one'] == entry['label'] == split[name]['label'], name
        encoded = [line.split() for line in label_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        assert all(len(x) == 5 for x in encoded) and Counter(x[0] for x in encoded) == native, name
        # Ground truth identity is checked independently of the labels consumed by detection training.
        for r in active:
            a,b,c,d = coordinates(r)
            yolo = ((a+c)/(2*w),(b+d)/(2*h),(c-a)/w,(d-b)/h)
            assert any(x[0] == r['class_id'] and max(abs(float(s)-t) for s,t in zip(x[1:],yolo,strict=True)) < 2.e-5
                       for x in encoded), (name,r['object_id'])
        condition = gt['condition']
        scenario[condition] += 1
        labels[actual] += 1
        types[gt['non_catalogue_type']] += native['0']
        record = by_sha[image_hash]
        assert record['pixel_sha256'] == entry['pixel_sha256']
        rows.append(dict(image_id=name, scene_id=gt['scene_id'], scene_group=gt['scene_group_id'], condition=condition,
                         width=w,height=h,image_path=key(path),source=entry['source_image'],
                         source_annotation=entry['source_annotation'],source_annotation_sha256=sha(original_annotation),
                         sha256=image_hash,pixel_sha256=record['pixel_sha256'],phash=record['phash'],
                         ground_truth=actual,non_catalogue_total=native['0'],non_catalogue_type=gt['non_catalogue_type']))
        signatures.append(record | {'actual':key(path),'kind':'reserved','derived_sha':image_hash})
    assert len({r['scene_group'] for r in rows}) == len(rows)
    assert len({r['scene_id'] for r in rows}) == len(rows)
    assert scenario == {f'stage3_{c}':len(read_csv(SEALED / f'splits/stage3_{c}.csv')) for c in ('normal','crowded','edge')}
    near = []
    for i, a in enumerate(signatures):
        for b in [*signatures[i+1:], *verified_provenance]:
            if a['derived_sha'] in (b['sha256'], b['derived_sha']) or a['pixel_sha256'] == b['pixel_sha256']:
                exact.append(dict(a=a['actual'],b=b['actual'],scope=b['kind']))
            distance = (int(a['phash'],2)^int(b['phash'],2)).bit_count()
            if distance <= 8:
                near.append(dict(a=a['actual'],b=b['actual'],scope=b['kind'],distance=distance))
    legacy = read_csv(SEALED / 'audit/old_image_hashes.csv')
    cross_archive = []
    for a in signatures:
        for b in legacy:
            if a['sha256'] == b['sha256'] or a['pixel_sha256'] == b['pixel_sha256']:
                exact.append(dict(a=a['actual'],b=b['path'],scope='older_data'))
            if (int(a['phash'],2)^int(b['phash'],2)).bit_count() <= 8:
                cross_archive.append(dict(a=a['actual'], b=b['path'], scope='older_data',
                                          distance=(int(a['phash'],2)^int(b['phash'],2)).bit_count()))
    write_csv(out / 'reserved_manifest_audited.csv', rows)
    if near or cross_archive:
        write_csv(out / 'near_duplicates.csv', [*near, *cross_archive])
        make_sheet(out,'near_duplicate_pairs', near + [r for r in cross_archive if (ROOT / r['b']).is_file()])
    result = dict(status='EXACT_OVERLAP' if exact else 'NEAR_REVIEW_REQUIRED' if near or cross_archive else 'PASS',
        audit_time=datetime.now().astimezone().isoformat(), manifest_files=len(paths), condition_counts=dict(scenario),
        truth_counts=dict(labels), active_id0=sum(types.values()), id0_scene_types=dict(types),
        near_pair_counts=dict(Counter(p['scope'] for p in near + cross_archive)), exact=exact,
        distinct_groups=len({r['scene_group'] for r in rows}), cross_public_scene_groups=0,
        reference_sha=sha(out/'frozen_candidate_manifest.json'), public_reference_size=len(provenance), older_reference_size=len(legacy),
        hash_method='Current file SHA256 checked against freeze/provenance. Decoded-pixel SHA256 and 64-bit DCT pHash (Hamming <=8) from byte-matched archived source inventory; includes 700 public/ruler/special and older-data inventory.',
        prior_use=ledger, post_freeze_full_access_log='NOT_AVAILABLE',
        legacy_git_index_count=0, parsed_labels_after_freeze=True)
    save(out/'data_audit.json',result)
    print(result, flush=True)
    assert not exact, 'Exact cross-partition duplicates. Stop before model execution.'


def warm(study):
    train = DATA / 'public/train/images'
    for name in ('A001.jpg','A002.jpg'):
        frame = load_image_bgr(str(train/name))
        raw = study.native.detector.infer(frame, REFERENCE)
        Masks(study,frame,[next(o for o in raw['objects'] if o['class_id'] == 5)])
        execute(study.native,frame,raw,REFERENCE)


def measure(study, frame, cfg, h3, design):
    native = study.native
    native.detector.synchronize()
    start = perf_counter()
    raw = native.detector.infer(frame, REFERENCE)
    native.detector.synchronize()
    yolo = (perf_counter()-start)*1000
    unet = {}

    def capture(*args, **kwargs):
        result, saved = variant(*args, **kwargs)
        for k in ('outer192_ms','hole256_ms','roi_ms','mask_postprocess_ms'):
            unet[k] = result[-1][k]
        return result,saved

    s = bind(session,variant=capture)(study, frame, raw, REFERENCE, cfg, h3, check_cache=True)
    s[-1].update(unet, unet_forward_ms=unet['outer192_ms']+unet['hole256_ms'])
    a,b,ca,cb,events,qualified,timing = s
    old = candidates(native, frame, raw, s, design)
    residual = cb.residual.astype(bool) if cb.residual is not None else None
    results = {'A': (a, ca.residual, 0, 0.), 'B': (b, residual, 0, 0.),
               'C':old['P1'], 'D':old['P2'], 'E':old['P3']}
    for k,(result,_,_,_) in results.items():
        validate_result(result, 'baseline3', frame.shape)
        validate_pair(raw, a, result, REFERENCE)
        assert a['status'] == 'REVIEW' or result == a
        assert result['objects'] == (a if k == 'A' else b)['objects']
    return raw, results, s, yolo


def rle(mask):
    if mask is None:
        return None
    flat = mask.astype(bool).ravel()
    idx = np.flatnonzero(np.diff(np.r_[False,flat,False]))
    return {'shape':list(mask.shape), 'runs':[idx[::2].tolist(), (idx[1::2]-idx[::2]).tolist()]}


def instances(result):
    fg = result['inspection']['foreground']
    support = fg.get('measured_shape_support', [])
    return [r | {'support_fraction':r['foreground_pixels']/r['shape_pixels'] if r['shape_pixels'] else None} for r in support]


def prediction(result, remaining, n, ms, timing, yolo, mode):
    aux = 0. if mode=='A' else timing['H3_cached_aux_ms']+ms
    count = int(remaining.sum()) if remaining is not None else None
    return dict(**record_scores(result), observed_counts=result['counts'], difference=result['difference'],
                objects=result['objects'], foreground_support=instances(result),
                calibration_compatible=result['inspection']['calibration_compatible'],
                residual_excluded=n,residual_remaining=count,residual_before=None if count is None else count+n,
                auxiliary_ms=aux, semantic_ms=ms, processing_ms=yolo+timing['base_ms']+aux)


def paired_mask_stats(qualified, raw, frame):
    from semantic import sites
    from residual import box_plane, plane
    grid = (1008,756)
    out = []
    for obj, masks in qualified:
        roi, outer, hole = masks
        actual = sites(grid,frame.shape[:2],obj,raw['objects'],masks)
        p = plane(hole,roi,grid,frame.shape[:2])
        peer = np.zeros(grid,bool)
        for other in raw['objects']:
            if other['detection_id'] != obj['detection_id']:
                peer |= box_plane(other,grid,frame.shape[:2],False)
        out.append(dict(detection_id=obj['detection_id'], trusted=actual is not None,
                        hole_pixels=int(p.sum()),peer_overlap_pixels=int((p&peer).sum()), hole_rle=rle(p)))
    return out


def replay(out, phase):
    lock = validate_lock(out)
    check = load(out/'data_audit.json')
    if check['status'] != 'PASS':
        receipt = load(out/'near_review.json')
        assert check['status'] == 'NEAR_REVIEW_REQUIRED' and receipt['confirmed_leakage'] == 0
        assert receipt['audit_sha256'] == sha(out/'data_audit.json')
    prior = load(out/'val80_preflight.json') if phase == 'run' else None
    if prior:
        assert prior['freeze_sha256'] == sha(out/'frozen_candidate_manifest.json') and prior['parity'] == 'EXACT'
    cfg,h3,design = load(QC),load(H3),lock['semantic_design']
    study, checkpoint = hardware()
    assert sha(checkpoint) == lock['hashes'][key(checkpoint)]
    warm(study)
    if phase == 'preflight':
        assert not (out/'val80_preflight.json').exists()
        control = by_id([r for r in read_csv(HISTORY/'per_image_results.csv') if r['variant']=='A'])
        history = {(r['image_id'],r['variant']):r for r in read_csv(HISTORY/'per_image_results.csv')}
        truth = {k:0 for k in NAMES}
        for i,name in enumerate(control,1):
            path = DATA/'public/validation/images'/name
            frame = load_image_bgr(str(path))
            _, answers, _, _ = measure(study,frame,cfg,h3,design)
            for k,(v,r,n,_) in answers.items():
                prev = history[name,PREVIOUS[k]]
                assert record_scores(v)['reasons']==prev['reasons'] and v['status']==prev['final'], (name,k)
                assert int(r.sum())==int(prev['residual_remaining']) and n==int(prev['excluded']), (name,k)
                truth[k] += v['status']==prev['truth']
            if i%20==0:
                print(f'Val80 preflight {i}/80',flush=True)
        report = {k:v/len(control) for k,v in truth.items()}
        assert report==lock['val80_history_accuracy']
        save(out/'val80_preflight.json',dict(parity='EXACT', accuracy=report, checked_frames=len(control),
             freeze_sha256=sha(out/'frozen_candidate_manifest.json'), scope='All five modes: status, review reasons, excluded and remaining pixels.'))
        return
    trace = out/'inference_trace.jsonl'
    assert not (out/'verification.json').exists()
    done = {r['image_id'] for r in read_trace(trace)} if trace.exists() else set()
    paths = reserved_images()
    with trace.open('a',encoding='utf-8') as stream:
        for i,path in enumerate(paths,1):
            if path.name in done:
                continue
            frame = load_image_bgr(str(path))
            raw, answers, s, yolo = measure(study,frame,cfg,h3,design)
            _,_,ca,cb,events,qualified,timing = s
            payload = dict(image_id=path.name, shared_yolo=raw['objects'], h3_events=events,
                           qualified_sites=paired_mask_stats(qualified,raw,frame), yolo_ms=yolo,
                           timings=timing, v2_residual=rle(ca.residual), h3_residual=rle(cb.residual),
                           outcomes={k:prediction(*v,timing,yolo,k) for k,v in answers.items()})
            for k in 'CDE':
                _, remaining, removed, _ = answers[k]
                if removed:
                    payload['outcomes'][k]['removed_rle'] = rle(cb.residual.astype(bool)&~remaining)
            stream.write(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
            if i%10==0:
                print(f'Reserved {i}/{len(paths)}',flush=True)
    validate_lock(out)


def read_trace(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('audit','preflight','run'))
    parser.add_argument('--out',type=Path,default=HERE)
    args = parser.parse_args()
    if args.phase=='audit':
        audit(args.out)
    else:
        replay(args.out,args.phase)


if __name__ == '__main__':
    main()
