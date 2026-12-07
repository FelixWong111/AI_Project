"""Build the P03 ROI contour annotation package from an explicit development allowlist."""
import csv
import hashlib
import itertools
import json
import shutil
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/mechanical_components_v2'
OUTPUT = ROOT / 'outputs/unet_annotation_package'
BATCHES = ('batch_01_pilot', 'batch_02_expansion', 'batch_03_remaining')
FAMILIES = ('legal_washer', 'id0_washer', 'legal_long_screw', 'legal_thick_screw',
            'legal_thin_screw', 'id0_screw')
CLASS_FAMILY = {'1': FAMILIES[2], '2': FAMILIES[3], '3': FAMILIES[4], '5': FAMILIES[0]}
TYPE_FAMILY = {'M4x40_screw': FAMILIES[5], 'M4_small_washer': FAMILIES[1], 'M6_cap_nut': 'other'}
NOMINAL_FAMILY = {'M4×40长螺丝': FAMILIES[5], 'M4小垫片': FAMILIES[1], 'M6盖型螺母': 'other'}

# Visual review of cropped original ID0 rectangles with mixed or absent image-level subtype.
# Characters: screw, washer, other. Order is ID0 rectangles only, in original rectangle order.
ID0_VISUAL = {
    'D18': 'so', 'D45': 'sw', 'D46': 'so', 'D48': 'sow', 'D49': 'wos',
    'E38': 'ow', 'E40': 'sw', 'E41': 'swo', 'E42': 'ows', 'F08': 's',
    'F10': 's', 'F12': 'w', 'F13': 'o', 'F15': 's', 'F17': 's',
    'F18': 'w', 'F19': 'w', 'F20': 'o', 'F21': 'o', 'G14': 'osw',
}
VISUAL_FAMILY = {'s': FAMILIES[5], 'w': FAMILIES[1], 'o': 'other'}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def path_in(directory, path):
    path = (ROOT / path).resolve()
    assert path.parent == directory.resolve(), path
    return path


def relative(path):
    return path.relative_to(ROOT).as_posix()


def rectangle(shape):
    points = np.asarray(shape['points'], dtype=float)
    low, high = points.min(axis=0), points.max(axis=0)
    return [*low, *high]


def add_targets(row, gt):
    annotation = read_json(row['label'])
    assert not annotation.get('imageData'), row['id']
    rectangles = [shape for shape in annotation['shapes'] if shape['shape_type'] == 'rectangle']
    assert len(rectangles) == len(annotation['shapes']) == len(gt)
    available_types = row['subtype'].split(';') if row['subtype'] else []
    ambiguous = len(available_types) != 1
    id_zeroes = [i for i, obj in enumerate(gt) if obj['class_id'] == '0']
    visual = ID0_VISUAL.get(Path(row['id']).stem, '')
    if ambiguous and id_zeroes:
        assert not visual or len(visual) == len(id_zeroes), row['id']
    visual_by_index = dict(zip(id_zeroes, visual))
    group_ids = {shape['group_id'] for shape in rectangles if shape.get('group_id') is not None}
    targets = []
    for index, (shape, obj) in enumerate(zip(rectangles, gt)):
        box = rectangle(shape)
        cid = obj['class_id']
        assert obj['object_id'] == str(index + 1) and obj['ignore'] == '0'
        assert np.allclose(box, [float(obj[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')], atol=1e-8, rtol=0)
        family, exact, evidence = CLASS_FAMILY.get(cid, 'other'), '', 'human_box_and_class'
        if cid == '0':
            if not ambiguous:
                exact = available_types[0]
                family, evidence = TYPE_FAMILY.get(exact, 'unresolved_id0'), 'human_box_and_source_subtype'
            else:
                family = VISUAL_FAMILY.get(visual_by_index.get(index), 'unresolved_id0')
                options = [kind for kind in available_types if TYPE_FAMILY.get(kind) == family]
                exact = options[0] if len(options) == 1 else 'UNKNOWN'
                evidence = 'human_box_and_visual_family' + ('_and_source_subtype' if exact != 'UNKNOWN' else '')
        if family == 'other':
            continue
        group = shape.get('group_id')
        if group is None or sum(other.get('group_id') == group for other in rectangles) != 1:
            group = index + 1
            while group in group_ids:
                group += len(rectangles)
        group_ids.add(group)
        targets.append(dict(family=family, class_id=cid, spec=exact, evidence=evidence,
                            box=box, rectangle_number=index + 1, group_id=group))
    return targets


def examine(row):
    with Image.open(row['image']) as picture:
        assert list(picture.size) == row['size'], row['id']
        assert picture.mode == 'RGB'
        if row['label']:
            label = read_json(row['label'])
            assert label['imagePath'] in {row['image'].name, row['raw_name']}, row['id']
            assert [label['imageWidth'], label['imageHeight']] == row['size']
        oriented = ImageOps.exif_transpose(picture)
        gray = np.asarray(oriented.convert('L').resize((32, 32), Image.Resampling.LANCZOS), np.float32)
        dct = cv2.dct(gray)[:8, :8].ravel()[1:]
        bits = dct > np.median(dct)
        row['phash'] = sum(int(bit) << n for n, bit in enumerate(bits))
        row['pixel_sha'] = hashlib.sha256(picture.tobytes()).hexdigest()
        row['has_gps'] = bool(picture.getexif().get(34853))
        row['has_private_metadata'] = bool(picture.getexif()) or any(k in picture.info for k in ('xmp', 'comment', 'photoshop'))
    return row


def jpeg_without_private_metadata(data):
    """Keep JPEG scan/DCT data and color metadata; remove identifying containers."""
    assert data.startswith(b'\xff\xd8')
    out = bytearray(data[:2])
    index = 2
    while index < len(data):
        start = index
        assert data[index] == 255
        while data[index] == 255:
            index += 1
        marker = data[index]
        index += 1
        if marker == 0xDA:
            return out + data[start:]
        end = index + int.from_bytes(data[index:index + 2], 'big')
        assert end >= index + 2 and end <= len(data)
        payload = data[index + 2:end]
        retained_container = (
            (marker == 0xE0 and payload.startswith(b'JFIF\x00')) or
            (marker == 0xE2 and payload.startswith(b'ICC_PROFILE\x00')) or
            (marker == 0xEE and payload.startswith(b'Adobe'))
        )
        if retained_container or not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            out.extend(data[start:end])
        if marker == 0xE1 and payload.startswith(b'Exif\x00\x00'):
            exif = Image.Exif()
            exif.load(payload)
            orientation = exif.get(274, 1)
            if orientation != 1:
                minimal = Image.Exif()
                minimal[274] = orientation
                encoded = minimal.tobytes()
                out.extend(b'\xff\xe1' + struct.pack('>H', len(encoded) + 2) + encoded)
        index = end
    raise ValueError('JPEG has no scan')


def clean_png(data):
    """Keep image/color chunks verbatim; remove EXIF and textual chunks."""
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    out, index = bytearray(data[:8]), 8
    while index + 12 <= len(data):
        end = index + int.from_bytes(data[index:index + 4], 'big') + 12
        assert end <= len(data)
        kind = data[index + 4:index + 8]
        if kind not in (b'eXIf', b'tEXt', b'zTXt', b'iTXt', b'tIME'):
            out.extend(data[index:end])
        if kind == b'IEND':
            assert end == len(data)
            return out
        index = end
    raise ValueError('PNG has no end chunk')


def counts(row):
    return Counter(t['family'] for t in row['targets'] if t['family'] in FAMILIES)


def associated_counts(row):
    c = counts(row)
    return sum(c[k] for k in FAMILIES[:2]), sum(c[k] for k in FAMILIES[2:])


def choose_batches(rows):
    """Choose whole images with quota bounds, distinct groups and representative views."""
    available = list(rows)
    selected = []
    used_groups = set()

    def eligible(row, limit_w, limit_s):
        w, s = associated_counts(row)
        return (w <= limit_w and s <= limit_s and not row['roi_failed']
                and row['group'] not in used_groups
                and all(t['family'] in FAMILIES for t in row['targets'])
                and all(not (t['box'] and
                             (min(t['box'][:2]) < 2 or t['box'][2] > row['size'][0] - 2
                              or t['box'][3] > row['size'][1] - 2)) for t in row['targets']))

    def novelty(row, existing):
        related = [other for other in existing if row['source'] == other['source']]
        if row['specimen'] != 'UNKNOWN':
            related = [other for other in related if row['specimen'] == other['specimen']]
        return min(((row['phash'] ^ other['phash']).bit_count() for other in related), default=63)

    def take(row, batch):
        row['batch'] = BATCHES[batch]
        selected.append(row)
        available.remove(row)
        used_groups.add(row['group'])

    for batch, quota in enumerate(((24, 16), (45, 55))):
        # Start with real multi-part scenes across collection conditions.
        for condition in ('normal', 'crowded', 'edge'):
            left_w = quota[0] - sum(associated_counts(x)[0] for x in selected)
            left_s = quota[1] - sum(associated_counts(x)[1] for x in selected)
            options = [r for r in available if r['source'] == 'train' and r['condition'] == condition
                       and eligible(r, left_w, left_s) and all(associated_counts(r))]
            if options:
                take(max(options, key=lambda r: (novelty(r, selected), counts(r)[FAMILIES[1]] + counts(r)[FAMILIES[5]])), batch)
        while True:
            left_w = quota[0] - sum(associated_counts(x)[0] for x in selected)
            left_s = quota[1] - sum(associated_counts(x)[1] for x in selected)
            options = [r for r in available if eligible(r, left_w, left_s)]
            if not options or left_w + left_s == 0:
                break
            present = sum((counts(x) for x in selected), Counter())
            by_specimen = Counter(x['specimen'] for x in selected if x['specimen'] != 'UNKNOWN')

            def score(row):
                w, s = associated_counts(row)
                rare = sum(n / (1 + present[k]) for k, n in counts(row).items())
                return (6 * rare + novelty(row, selected) / 10 + (w + s) * (.12 if batch == 0 else .8)
                        - .35 * by_specimen[row['specimen']])

            take(max(options, key=score), batch)
    for row in available:
        row['batch'] = BATCHES[2]


def inventory():
    manifests = DATA / 'manifests'
    train = read_csv(manifests / 'train.csv')
    special = read_csv(DATA / 'size_special/manifest.csv')
    development = [r for r in special if r['experiment_split'] == 'development']
    calibration = read_csv(DATA / 'calibration/calibration_manifest.csv')
    gt = defaultdict(list)
    for row in read_csv(DATA / 'public/train/ground_truth_objects.csv'):
        gt[row['image_id']].append(row)
    provenance = {r['image_id']: r for r in read_csv(manifests / 'provenance.csv')}
    public_counts = {}
    public_groups = {}
    for part in ('train', 'validation', 'stage2_test'):
        if part == 'train':
            records = train
        else:
            records = read_csv(manifests / (part + '.csv'))
        files = {p.name for p in (DATA / f'public/{part}/images').iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        assert files == {r['image_id'] for r in records}
        public_counts[part] = len(files)
        public_groups[part] = {r['scene_group_id'] for r in records}
    for a, b in itertools.combinations(public_groups, 2):
        assert not public_groups[a] & public_groups[b]
    for folder, keys in [(DATA/'size_special/development', development),
                         (DATA/'size_special/regression_used', [r for r in special if r['experiment_split']=='retained_scene_validation']),
                         (DATA/'calibration/ruler_images', calibration)]:
        expected = {r['image_id'] for r in keys}
        found = {p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        assert found == expected
    ranges = dict(public_counts, size_development=len(development), size_regression=len(special)-len(development),
                  rulers=len(calibration))
    historical = read_json(ROOT/'docs/stage3/dataset_audit/audit_summary.json')
    ranges['stage3_reserved_historical_aggregate'] = historical['stage3']['images']
    rows = []
    for r in train:
        obj = dict(id=r['image_id'], image=path_in(DATA/'public/train/images', r['image_path']),
                   label=path_in(DATA/'public/train/annotations', r['annotation_path']),
                   source='train', scene=r['scene_id'], group=r['scene_group_id'],
                   specimen=r['physical_sample_id'] or 'UNKNOWN', condition=r['condition'],
                   roi_failed=False, size=[int(r['width']), int(r['height'])], subtype=r['non_catalogue_type'],
                   raw_name=Path(provenance[r['image_id']]['source']).name)
        obj['targets'] = add_targets(obj, gt[obj['id']])
        rows.append(obj)
    assert {r['label'].name for r in rows} == {p.name for p in (DATA/'public/train/annotations').glob('*.json')}
    for r in development:
        image = path_in(DATA/'size_special/development', r['image_path'])
        assert not image.with_suffix('.json').exists()
        cid = r['official_class_id']
        family = CLASS_FAMILY.get(cid, 'other')
        if cid == '0':
            family = NOMINAL_FAMILY[r['nominal_specification']]
        target = dict(family=family, class_id=cid, spec=r['nominal_specification'],
                      evidence='specimen_manifest_only_p03_verify', box=None, rectangle_number='', group_id=1)
        rows.append(dict(id=r['image_id'], image=image, label=None, source='size_development',
                         scene=r['scene_id'] or 'UNKNOWN', group=r['scene_id'] or 'UNKNOWN',
                         specimen=r['physical_sample_id'] or 'UNKNOWN', condition=r['capture_conditions'] or 'UNKNOWN',
                         roi_failed=bool(r['roi_error']), size=[int(r['width']), int(r['height'])],
                         subtype=r['nominal_specification'], targets=[] if family == 'other' else [target]))
    forbidden_sources = {r[k] for r in provenance.values() if r['kind'] in
                         ('validation','stage2_test','size_retained_scene_validation','ruler')
                         for k in ('source_sha256','derived_sha256')}
    for r in special:
        if r['experiment_split'] != 'development':
            forbidden_sources.update((r['derived_sha256'],r['source_sha256']))
    return rows, ranges, provenance, public_groups, forbidden_sources


def digest_inputs(rows, provenance):
    registry = read_json(ROOT/'config/model_registry.json')
    protection = set(registry['shared_files'])
    for entry in registry['models'].values():
        protection.update(entry['files'])
    protection.update(('app.py','predict.py','src/p07_bridge.py','config/p07.json','config/model_registry.json'))
    original, sources = {}, {ROOT/p for p in protection}
    for r in rows:
        record = provenance[r['id']]
        assert record['kind'] in ('train','size_development')
        assert (ROOT/record['derived']).resolve() == r['image']
        original[r['image']] = record['derived_sha256']
        source = ROOT/record['source']
        if not source.resolve().is_relative_to((ROOT/'数据集').resolve()):
            raise ValueError('Original image outside permitted dataset source')
        original[source] = record['source_sha256']
        sources.update((r['image'], source))
        if r['label']:
            for p in (r['label'], source.with_suffix('.json')):
                original[p] = record['annotation_source_sha256']
                sources.add(p)
    with ThreadPoolExecutor(max_workers=4) as pool:
        before = dict(zip(sources, pool.map(sha, sources)))
    assert all(before[path] == digest for path, digest in original.items())
    return before


def summarize(rows):
    result = []
    scopes = [('audit_input', rows)]
    selected = [r for r in rows if r.get('batch')]
    scopes.extend([('package', selected), *((name, [r for r in selected if r['batch']==name]) for name in BATCHES)])
    for scope, images in scopes:
        for source in ('all','train','size_development'):
            group = [r for r in images if source=='all' or r['source']==source]
            for family in ('all', *FAMILIES, 'unresolved_id0'):
                targets = [(r,t) for r in group for t in r['targets'] if t['family']==family or family=='all']
                total = sum(t['family'] in FAMILIES for _,t in targets)
                result.append(dict(scope=scope,source_dataset=source,target_type=family,
                    total_source_images=len(group) if family=='all' else '',
                    images_with_target=len({r['id'] for r,_ in targets}),instances=len(targets),
                    human_box_instances=sum(t['box'] is not None for _,t in targets),
                    pending_box_instances=sum(t['box'] is None for _,t in targets),
                    reusable_polygons=0,expected_new_polygons=2*total,
                    known_physical_objects=len({r['specimen'] for r,_ in targets if r['specimen']!='UNKNOWN'}),
                    scene_groups=len({r['group'] for r,_ in targets if r['group']!='UNKNOWN'})))
    return result


def copy_and_verify(row):
    dest = OUTPUT/row['batch']/row['id']
    label_path = dest.with_suffix('.json')
    original = row['image'].read_bytes()
    data = jpeg_without_private_metadata(original) if dest.suffix.lower() in ('.jpeg','.jpg') else clean_png(original)
    dest.write_bytes(data)
    annotation = read_json(row['label']) if row['label'] else dict(
        version='6.3.1', flags={}, shapes=[], imageHeight=row['size'][1], imageWidth=row['size'][0])
    copy = {**annotation, 'imagePath':dest.name, 'imageData':None}
    write_json(label_path,copy)
    loaded = read_json(label_path)
    assert loaded == copy and loaded['shapes'] == annotation['shapes']
    assert loaded['imagePath'] == dest.name and [loaded['imageWidth'],loaded['imageHeight']] == row['size']
    with Image.open(row['image']) as source, Image.open(dest) as final:
        assert source.mode == final.mode == 'RGB' and source.size == final.size
        assert source.getexif().get(274,1) == final.getexif().get(274,1)
        assert set(final.getexif()) <= {274}
        assert not getattr(final, 'text', {})
        assert not any(k in final.info for k in ('xmp','comment','photoshop'))
        assert source.info.get('icc_profile') == final.info.get('icc_profile')
        assert hashlib.sha256(final.tobytes()).hexdigest() == row['pixel_sha']
    return dict(package_image_path=dest.relative_to(OUTPUT).as_posix(),
                package_annotation_path=label_path.relative_to(OUTPUT).as_posix(),
                package_sha256=sha(dest), stripped_private_metadata=original!=data)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Output already exists: {OUTPUT}')
    rows, ranges, provenance, split_groups, forbidden = inventory()
    before = digest_inputs(rows,provenance)
    print('Verified source inventory and hashes:',ranges,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(examine,rows))
    seen = {}
    excluded = []
    eligible = []
    for r in rows:
        record = provenance[r['id']]
        assert before[r['image']]==record['derived_sha256']
        assert not {record['source_sha256'],record['derived_sha256']} & forbidden
        key = (tuple(r['size']),r['pixel_sha'])
        if key in seen:
            excluded.append(dict(image=r['id'], reason='EXACT_DECODED_DUPLICATE', paired=seen[key]))
        elif not r['targets']:
            excluded.append(dict(image=r['id'], reason='NO_TARGET_FAMILY'))
        else:
            eligible.append(r)
        seen.setdefault(key,r['id'])
    assert len({r['id'].casefold() for r in eligible}) == len(eligible)
    choose_batches(eligible)
    assert not (split_groups['validation'] | split_groups['stage2_test']) & {r['group'] for r in eligible}
    summary = summarize(rows)
    print('Whole-image batches:',[(r['scope'],r['images_with_target'],r['instances'])
          for r in summary if r['source_dataset']=='all' and r['target_type']=='all'],flush=True)
    OUTPUT.mkdir()
    for name in BATCHES:
        (OUTPUT/name).mkdir()
    records = []
    targets = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index,(row,files) in enumerate(zip(eligible,pool.map(copy_and_verify,eligible)),1):
            washer,screw = associated_counts(row)
            unknown = len(row['targets']) - washer - screw
            notes = []
            if row['label'] is None:
                notes.append('专项样件记录仅作定位及核对。请确认实际零件后新增人工矩形框与轮廓。')
            if row['roi_failed']:
                notes.append('旧自动 ROI 未定位，人工缩略图确认垫圈可见。')
            if any(t['class_id']=='0' and t['spec']=='UNKNOWN' for t in row['targets']):
                notes.append('ID0 家族由原框可见形态确认，具体规格 UNKNOWN。')
            if unknown:
                notes.append('含归属待核 ID0，需 P03 确认后再标。')
            records.append(dict(image_id=row['id'],original_image_path=relative(row['image']),
                original_annotation_path=relative(row['label']) if row['label'] else 'NONE',
                original_capture_path=provenance[row['id']]['source'], package_image_path=files['package_image_path'],
                package_annotation_path=files['package_annotation_path'], source_dataset=row['source'],batch=row['batch'],
                scene_id=row['scene'],scene_group=row['group'],physical_object_id=row['specimen'],condition=row['condition'],
                washer_count=washer,screw_count=screw,unknown_target_count=unknown,expected_polygon_count=2*(washer+screw),
                annotation_status='PENDING_POLYGONS' if row['label'] else 'PENDING_BOX_AND_POLYGONS',
                notes=' '.join(notes), source_sha256=before[row['image']], package_sha256=files['package_sha256'],
                pixel_sha256=row['pixel_sha'], stripped_private_metadata=files['stripped_private_metadata']))
            for t in row['targets']:
                targets.append(dict(image_id=row['id'],batch=row['batch'],rectangle_number=t['rectangle_number'],
                    polygon_group_id=t['group_id'],family=t['family'],original_class_id=t['class_id'],
                    source_nominal_spec=t['spec'],evidence=t['evidence'],
                    bbox_xyxy=json.dumps(t['box']) if t['box'] else '', visibility_review=''))
            if index%100==0:
                print(f'Copied and verified {index}/{len(eligible)} pairs',flush=True)
    assert {f.name for b in BATCHES for f in (OUTPUT/b).iterdir() if f.suffix.lower() in IMAGE_SUFFIXES} == {r['id'] for r in eligible}
    for batch in BATCHES:
        files = list((OUTPUT/batch).iterdir())
        expected = {r['id'] for r in eligible if r['batch']==batch}
        assert {f.name for f in files if f.suffix.lower() in IMAGE_SUFFIXES} == expected
        assert {f.name for f in files if f.suffix=='.json'} == {Path(n).with_suffix('.json').name for n in expected}
    write_csv(OUTPUT/'annotation_manifest.csv',records)
    write_csv(OUTPUT/'target_manifest.csv',targets)
    write_csv(OUTPUT/'dataset_summary.csv',summary)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(lambda p: sha(p)==before[p],before)), 'Original source or protected project file changed'
    near = Counter()
    for a,b in itertools.combinations(eligible,2):
        if (a['phash'] ^ b['phash']).bit_count() <= 8:
            near['all_allowed_pairs_le_8'] += 1
            if a['source']==b['source']=='size_development' and a['specimen']==b['specimen']:
                near['known_same_specimen_pairs'] += 1
    known = read_json(ROOT/'results/data_manifests/mechanical_components_v2/duplicates.json')
    train_names = {r['id'] for r in rows if r['source']=='train'}
    history = Counter(sum(n in train_names for n in (q['image_a'],q['image_b'])) for q in known['near_candidates'])
    write_json(OUTPUT/'verification.json',dict(status='PASS_WITH_DOCUMENTED_DATA_LIMITATIONS',dataset_counts=ranges,
        pair_count=len(records), raw_train_labelme_pairs=sum(bool(r['label']) for r in rows),
        special_existing_labelme_pairs=sum(bool(r['label']) for r in rows if r['source']=='size_development'),
        image_and_box_integrity=True, unique_across_batches=True, train_scene_groups=len(split_groups['train']),
        normalized_legacy_image_paths=sum(r['label'] is not None and r['id']!=r['raw_name'] for r in eligible),
        confirmed_special_specimens=len({r['specimen'] for r in eligible if r['source']=='size_development'}),
        full_train_physical_ids_known=sum(r['source']=='train' and r['specimen']!='UNKNOWN' for r in rows),
        original_and_protected_files_rehashed=len(before),original_and_protected_sha256_unchanged=True,
        allowed_scope_only=True, no_cross_partition_match_in_recorded_file_sha_or_public_scene_groups=True,
        specialty_regression_specimens_shared=True, forbidden_image_pixels_rehashed=False,
        stage3_reserved='NOT_ACCESSED_HISTORICAL_AGGREGATE_ONLY',gps_removed=sum(r['has_gps'] for r in eligible),
        private_metadata_detected=sum(r['has_private_metadata'] for r in eligible),
        sanitized_files=sum(r['stripped_private_metadata'] for r in records),
        historical_near_candidates_both_train=history[2],historical_near_candidates_one_train=history[1],
        historical_near_candidates_are_not_verified_leakage=True, fresh_allowed_phash_candidates=dict(near),
        excluded=excluded))
    print('Package verified:',OUTPUT,len(records),flush=True)


if __name__ == '__main__':
    main()
