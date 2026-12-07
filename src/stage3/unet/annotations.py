"""LabelMe intake and immutable split manifests for the ROI experiment."""
import base64
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'datasets/mechanical_components_v2'
LABELS = ('washer_outer', 'washer_inner', 'screw_outer', 'screw_shaft')
CLASSES = ('non_catalogue', 'long_screw', 'thick_screw', 'thin_screw', 'hex_nut', 'flat_washer')
CURRENT_DATASET = Path('data/stage3/unet/dataset_v002')
BOUNDARY_STATUS = 'ACCEPTED_BOUNDARY_TOLERANCE'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dataset_split(dataset, version=None):
    receipt = dataset/'dataset_receipt.json'
    if version is None and receipt.is_file():
        version = read_json(receipt).get('active_split')
    if not version:
        choices = sorted(p.name for p in (dataset/'splits').iterdir()
                         if p.is_dir() and (p/'train.csv').is_file() and (p/'val.csv').is_file())
        if len(choices)!=1:
            raise ValueError('Specify --split-version for this dataset')
        version = choices[0]
    return dataset/'splits'/version


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reference(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def rectangle(shape):
    points = np.asarray(shape['points'], dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError('INVALID_BOX')
    return np.r_[points.min(axis=0), points.max(axis=0)]


def polygon(shape, size):
    p = np.asarray(shape['points'], dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() or (p<0).any() or (p>=size).any():
        raise ValueError('POLYGON_OUT_OF_FRAME_OR_MALFORMED')
    # LabelMe can repeat the first vertex or a vertex on a straight edge.
    p = p[np.any(p != np.roll(p, 1, axis=0), axis=1)]
    if len(p)<3 or cv2.contourArea(p.astype(np.float32)) < 16:
        raise ValueError('DEGENERATE_OR_SMALL_POLYGON')
    a,b = p[:,None],np.roll(p,-1,axis=0)[:,None]
    c,d = p[None,:],np.roll(p,-1,axis=0)[None,:]

    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]

    # Ignore adjacent segments, which share an endpoint by definition.
    ii,jj = np.triu_indices(len(p),2)
    keep = (ii!=0)|(jj!=len(p)-1)
    ii,jj = ii[keep],jj[keep]
    x,y,u,v = (cross(b-a,c-a)[ii,jj],cross(b-a,d-a)[ii,jj],cross(d-c,a-c)[ii,jj],cross(d-c,b-c)[ii,jj])
    overlaps = np.minimum(np.maximum(a,b),np.maximum(c,d))[ii,jj] - np.maximum(np.minimum(a,b),np.minimum(c,d))[ii,jj]
    touching = (np.abs(x)<1e-7)|(np.abs(y)<1e-7)|(np.abs(u)<1e-7)|(np.abs(v)<1e-7)
    on_segments = (x*y<=1e-7)&(u*v<=1e-7)&(overlaps>=-1e-7).all(axis=1)
    if np.any((x*y<-1e-7)&(u*v<-1e-7)) or np.any(touching & on_segments):
        raise ValueError('SELF_INTERSECTION')
    return p


def region_masks(outer, inner):
    lo = np.floor(np.minimum(outer.min(axis=0),inner.min(axis=0))).astype(int)
    hi = np.ceil(np.maximum(outer.max(axis=0),inner.max(axis=0))).astype(int)
    masks = np.zeros((2,*(hi-lo+1)[::-1]),np.uint8)
    for mask,points in zip(masks,(outer,inner)):
        cv2.fillPoly(mask,[np.rint(points-lo).astype(np.int32)],1)
    return masks


class ChildOutsideOuter(ValueError):
    def __init__(self, offset, fraction):
        super().__init__(f'CHILD_OUTSIDE_OUTER ({offset:.2f} px, {fraction:.3%})')
        self.offset = offset


def validate_nested(outer, inner, washer):
    a,b = region_masks(outer,inner)
    outside = b & (1-a)
    if not outside.any():
        return 0.0
    # Allow only one diagonal raster pixel at the shared screw edge.
    distance = cv2.distanceTransform(1-a,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    offset = float(distance[outside>0].max())
    outline = outer.astype(np.float32)
    beyond = min(cv2.pointPolygonTest(outline,tuple(map(float,p)),True) for p in inner)
    if washer or offset > 1.415 or beyond < -.5:
        raise ChildOutsideOuter(offset, outside.sum()/b.sum())
    return offset


def allowed_sources():
    public = {x['image_id']:x for x in read_csv(DATA/'manifests/train.csv')}
    specialty = {x['image_id']:x for x in read_csv(DATA/'size_special/manifest.csv')
                 if x['experiment_split']=='development'}
    return public,specialty


def source_records(package):
    images = read_csv(package/'annotation_manifest.csv')
    public,special = allowed_sources()
    # Match only file identities mapped by the official Train and development manifests.
    return {Path(r['package_annotation_path']).name.casefold():r for r in images
            if ((r['source_dataset']=='train' and r['image_id'] in public and
                 r['original_image_path']==public[r['image_id']]['image_path'] and
                 r['original_annotation_path']==public[r['image_id']]['annotation_path'] and
                 r['scene_group']==public[r['image_id']]['scene_group_id'])
                or (r['source_dataset']=='size_development' and r['image_id'] in special and
                    r['original_image_path']==special[r['image_id']]['image_path'] and
                    r['physical_object_id']==special[r['image_id']]['physical_sample_id'] and
                    r['scene_group']==special[r['image_id']]['scene_id']))}


def image_evidence(path, row, package):
    image = ROOT/row['original_image_path']
    delivered = package/row['package_image_path']
    initial = package/row['package_annotation_path']
    for candidate in (delivered,initial):
        if not candidate.resolve().is_relative_to(package):
            raise ValueError('PACKAGE_PATH_OUTSIDE_ROOT')
    returned,original = read_json(path),read_json(initial)
    logical_batch = Path(row['package_annotation_path']).parent.name
    named_batch = next((p for p in path.parent.parts[::-1] if p.startswith('batch_') and len(p.split('_'))>=3
                        and p.split('_')[2] in ('pilot','expansion','remaining')),logical_batch)
    if named_batch!=logical_batch:
        raise ValueError('WRONG_BATCH_DIRECTORY')
    if sha(image)!=row['source_sha256'] or sha(delivered)!=row['package_sha256']:
        raise ValueError('IMAGE_SHA_CHANGED')
    with Image.open(image) as im:
        size = im.size
        if (returned.get('imagePath')!=delivered.name or original.get('imagePath')!=delivered.name or
                (returned.get('imageWidth'),returned.get('imageHeight'))!=size or
                (original.get('imageWidth'),original.get('imageHeight'))!=size):
            raise ValueError('IMAGE_PATH_OR_DIMENSIONS_MISMATCH')
        if returned.get('imageData'):
            binary = base64.b64decode(returned['imageData'], validate=True)
            with Image.open(io.BytesIO(binary)) as embedded:
                if embedded.size!=size or embedded.convert('RGB').tobytes()!=im.convert('RGB').tobytes():
                    raise ValueError('EMBEDDED_IMAGE_MISMATCH')
        gray = np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),np.float32)
    dct = cv2.dct(gray)[:8,:8].ravel()[1:]
    phash = sum(int(bit)<<i for i,bit in enumerate(dct>np.median(dct)))
    return returned,original,image,size,phash


def screw_boundary_fingerprint(pair):
    points = {label:pair[label]['points'] for label in LABELS[2:]}
    return hashlib.sha256(json.dumps(points, sort_keys=True, separators=(',',':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def approved_screw_boundaries():
    path = ROOT/'config/improvements/unet_boundary_acceptances.json'
    if not path.is_file():
        return {}
    return {r['instance_id']:r for r in read_json(path)['acceptances']}


def validate_targets(row, expected, returned, original, size, boundary_acceptances=None):
    problems,accepted = [],[]
    shapes = returned['shapes']
    old_rects = [x for x in original['shapes'] if x['shape_type']=='rectangle']
    rects = [x for x in shapes if x['shape_type']=='rectangle']
    issues = defaultdict(list)
    polygons = defaultdict(dict)
    target_groups = {int(t['polygon_group_id']) for t in expected}
    expected_labels = {int(t['polygon_group_id']):LABELS[:2] if 'washer' in t['family'] else LABELS[2:]
                       for t in expected}
    for s in shapes:
        if s['shape_type']=='rectangle':
            continue
        g,label = s.get('group_id'),s['label']
        if type(g) is not int or g not in target_groups:
            problems.append((g,'UNASSIGNED_SHAPE',label))
        elif s['shape_type']!='polygon' or label not in expected_labels[g] or label in polygons[g]:
            issues[g].append(f'WRONG_OR_DUPLICATE_POLYGON ({label})')
        else:
            polygons[g][label] = s
    if old_rects and len(old_rects)!=len(rects):
        return [],[(g,'RECTANGLE_COUNT_CHANGED','无法核对原矩形序号') for g in sorted(target_groups)] + problems
    has_unassigned_shapes = bool(problems)
    for t in expected:
        g = int(t['polygon_group_id'])
        kind = expected_labels[g]
        washer = kind[0]=='washer_outer'
        old_number = t['rectangle_number']
        if has_unassigned_shapes:
            issues[g].append('IMAGE_HAS_UNASSIGNED_SHAPES')
        try:
            if len(polygons[g])!=2:
                raise ValueError('MISSING_POLYGON')
            if old_number:
                idx = int(old_number)-1
                old_box, current = old_rects[idx],rects[idx]
                if current['points']!=old_box['points'] or current['label']!=old_box['label']:
                    raise ValueError('ORIGINAL_BOX_COORDINATES_OR_CLASS_CHANGED')
                if current!=old_box:
                    if {k:v for k,v in current.items() if k!='description'}!={k:v for k,v in old_box.items() if k!='description'}:
                        raise ValueError('ORIGINAL_BOX_ATTRIBUTES_CHANGED')
                    problems_for_description = True
                else:
                    problems_for_description = False
            else:
                candidates = [s for s in rects if s.get('group_id')==g]
                if len(candidates)==1:
                    old_box = candidates[0]
                elif len(rects)==len(expected)==1 and rects[0].get('group_id') is None:
                    old_box = rects[0]
                else:
                    raise ValueError('MISSING_OR_AMBIGUOUS_HUMAN_BOX')
                problems_for_description = False
            if not known_family(t) or old_box['label']!=CLASSES[int(t['original_class_id'])]:
                raise ValueError('CLASS_OR_FAMILY_UNVERIFIED')
            box = rectangle(old_box)
            if (box[:2]<0).any() or (box[2:]>size).any() or (box[2:]<=box[:2]).any():
                raise ValueError('BOX_OUT_OF_FRAME')
            outer,inner = (polygon(polygons[g][label],size) for label in kind)
            protrusion=max(0,float(np.max(np.r_[box[:2]-outer,outer-box[2:]])))
            if protrusion>2:
                raise ValueError(f'OUTER_EXCEEDS_ORIGINAL_BOX ({protrusion:.2f} px)')
            boundary_status = {}
            try:
                offset = validate_nested(outer,inner,washer)
            except ChildOutsideOuter as exc:
                decision = (boundary_acceptances or {}).get(f"{row.get('image_id')}#{g}")
                if (washer or not decision or decision['status']!=BOUNDARY_STATUS
                        or decision['source_sha256']!=row.get('source_sha256')
                        or decision['polygon_sha256']!=screw_boundary_fingerprint(polygons[g])):
                    raise
                offset = exc.offset
                boundary_status = {'boundary_audit_status': BOUNDARY_STATUS}
            if not issues[g]:
                accepted_points = ({label:polygons[g][label]['points'] for label in kind}
                                   if boundary_status else {kind[0]:outer.tolist(),kind[1]:inner.tolist()})
                accepted.append(dict(group_id=g, family=t['family'], class_id=int(t['original_class_id']),
                                     bbox=box.tolist(),width=size[0],height=size[1],
                                     polygons=accepted_points,
                                     raster_boundary_offset_px=offset,
                                     rectangle_description_normalized=problems_for_description, **boundary_status))
        except (ValueError,KeyError,IndexError,TypeError) as exc:
            issues[g].append(str(exc))
        problems.extend((g,item,'核对原图后修正该目标，保留原人工框') for item in issues[g])
    return accepted,problems


def known_family(target):
    return target['family'] in ('legal_washer','id0_washer','legal_long_screw','legal_thick_screw',
                                'legal_thin_screw','id0_screw')
