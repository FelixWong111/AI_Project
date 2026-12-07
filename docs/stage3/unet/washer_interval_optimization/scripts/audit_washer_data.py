"""Audit only manifest-listed size-special washers and freeze scene components."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
SIZE = ROOT / 'datasets/mechanical_components_v2/size_special'
DATA = ROOT / 'data/stage3/unet/dataset_v002'
PREVIOUS = HERE.parent
GEO = PREVIOUS / 'geometry_aware_optimization/runs/geo-20261206'
CACHE = ROOT / 'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z'
PROTOCOL = HERE / 'configs/experiment_protocol.json'
SETTINGS = ROOT / 'config/improvements/unet_system_ablation.json'
SELECTION = ROOT / 'models/release/baseline3/selection.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def table(path, rows, fields=None):
    headers = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, headers)
        writer.writeheader()
        writer.writerows(rows)


def protected():
    registry = load(ROOT / 'config/model_registry.json')
    files = registry['shared_files'] | registry['models']['baseline3']['files']
    files |= load(DATA / 'cleanup_baseline.json')['frozen_split_sha256']
    files[load(SETTINGS)['checkpoint']] = load(SETTINGS)['checkpoint_sha256']
    paths = {ROOT / p for p in files} | {
        DATA / 'accepted/instances.json', DATA / 'dataset_receipt.json', DATA / 'image_registry.csv',
        ROOT / 'app.py', ROOT / 'predict.py', ROOT / 'config/p07.json',
        ROOT / 'config/model_registry.json', SETTINGS, SELECTION}
    assert all(sha(ROOT / p) == known for p, known in files.items())
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def image_evidence(source):
    path = (ROOT / source['image_path']).resolve()
    folder = 'development' if source['experiment_split'] == 'development' else 'regression_used'
    assert path.parent == (SIZE / folder).resolve()
    digest = sha(path)
    assert digest == source['derived_sha256']
    with Image.open(path) as image:
        assert list(image.size) == [int(source['width']), int(source['height'])]
        image = ImageOps.exif_transpose(image).convert('RGB')
        pixel = hashlib.sha256(image.tobytes()).hexdigest()
        gray = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), np.float32)
    values = cv2.dct(gray)[:8, :8].ravel()[1:]
    signature = sum(int(bit) << i for i, bit in enumerate(values > np.median(values)))
    return digest, pixel, signature


def partition(rows, near_limit):
    groups = {r['image_id']: r['image_id'] for r in rows}

    def root(key):
        while key != groups[key]:
            key = groups[key]
        return key

    edges = []
    for a, b in combinations(rows, 2):
        hamming = (int(a['phash'], 16) ^ int(b['phash'], 16)).bit_count()
        keys = ('scene_id', 'sha256', 'pixel_sha256')
        reason = [k for k in keys if a[k] == b[k]]
        if hamming <= near_limit:
            reason.append('PHASH_CANDIDATE')
        if reason:
            i, j = a['image_id'], b['image_id']
            ra, rb = sorted((root(i), root(j)))
            groups[rb] = ra
            edges.append(dict(image_a=i, image_b=j, source_a=a['source_split'],
                              source_b=b['source_split'], hamming=hamming, reason='|'.join(reason)))
    reserved = {root(r['image_id']) for r in rows if r['source_split'] != 'development'}
    for row in rows:
        row['scene_component'] = root(row['image_id'])
        row['partition'] = ('holdout' if row['source_split'] != 'development' else
                            'quarantine' if row['scene_component'] in reserved else 'development')
    return edges


def audit(out):
    before = protected()
    sources = read_csv(SIZE / 'manifest.csv')
    assert len(sources) == 220 and len({r['image_id'] for r in sources}) == len(sources)
    sources = [s for s in sources if s['physical_sample_id'] in ('DIM-SPECIMEN-05', 'DIM-SPECIMEN-07')]
    geo = {r['image']: r for r in load(GEO / 'measurements_cache.json') if 'W1' in r['c0']}
    accepted = {r['instance_id']: r for r in load(DATA / 'accepted/instances.json')}
    train = {r['instance_id'] for r in read_csv(DATA / 'splits/split_v002/train.csv')}
    val = {r['instance_id'] for r in read_csv(DATA / 'splits/split_v002/val.csv')}
    assert set(accepted) == train | val and not (train & val)
    assert all(r['instance'] in train for r in geo.values())
    config = load(PROTOCOL)
    with ThreadPoolExecutor(max_workers=4) as workers:
        evidence = list(workers.map(image_evidence, sources))
    rows = []
    for s, (digest, pixel, signature) in zip(sources, evidence, strict=True):
        cid = s['official_class_id']
        name = s['image_id']
        p = geo.get(name)
        if p:
            a = accepted[p['instance']]
            assert (a['source_sha256'], p['sha'], p['specimen'], p['cid']) == (
                digest, digest, s['physical_sample_id'], cid)
            assert set(a['polygons']) == {'washer_outer', 'washer_inner'}
        nom_outer, nom_inner = config['nominal_mm'][cid]
        rows.append(dict(image_id=name, image_path=s['image_path'], scene_id=s['scene_id'],
                         specimen_id=s['physical_sample_id'], washer_id=p['instance'] if p else name+'#target',
                         category='ID5' if cid == '5' else 'ID0_SMALL_WASHER', truth_id=cid,
                         outer_diameter_ground_truth=nom_outer, inner_diameter_ground_truth=nom_inner,
                         ground_truth_type='USER_PROVIDED_NOMINAL_MM', caliper_truth='NOT_AVAILABLE',
                         polygon_outer_mm=p['polygon'].get('outer_diameter') if p else None,
                         polygon_inner_mm=p['polygon'].get('inner_diameter') if p else None,
                         annotation_quality='ACCEPTED_POLYGON' if p and p['polygon'] else 'NO_PAIRED_POLYGON',
                         source_split=s['experiment_split'], sha256=digest, pixel_sha256=pixel,
                         phash=f'{signature:016x}'))
    edges = partition(rows, config['near_duplicate_phash_max_hamming'])
    assert not ({r['scene_component'] for r in rows if r['partition']=='development'} &
                {r['scene_component'] for r in rows if r['partition']=='holdout'})
    table(out / 'scene_audit.csv', rows)
    table(out / 'duplicate_edges.csv', edges,
          ('image_a', 'image_b', 'source_a', 'source_b', 'hamming', 'reason'))
    counts = Counter((r['partition'], r['category'], r['annotation_quality']) for r in rows)
    save(out / 'audit.json', dict(
        protected=before, dataset_v002=dict(train=len(train), val=len(val), paired_washers=len(geo)),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in (
            SIZE/'manifest.csv', GEO/'measurements_cache.json', GEO/'provenance.json',
            PROTOCOL, PREVIOUS/'measurement_calibration/calibration-20261206-verified/freeze.json',
            PREVIOUS/'nominal_spec_validation/report.md', PREVIOUS/'interval_feasibility_report.md',
            ROOT/'outputs/stage3/unet/standard_spec_inventory/specimen_spec_manifest.csv')},
        counts=[dict(partition=k[0], category=k[1], annotation_quality=k[2], count=v) for k,v in counts.items()],
        total_size_special=220, other_targets_excluded=220-len(rows),
        across_original_split_edges=sum(e['source_a'] != e['source_b'] for e in edges)))
    assert protected() == before
    print(dict(counts), 'duplicate edges:', len(edges), flush=True)


if __name__ == '__main__':
    audit(HERE / 'results')
