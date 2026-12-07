"""Research-only local residual explanation and conservative decision replay."""
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np

from scripts.stage3.evaluate_geometry_oracle import bind
from src.improvements.unet_system_ablation import BOX, analyze_masks
from src.models.baseline3 import size_repaired as v2
from src.stage3.unet.dataset import Roi

UNCERTAIN = {'UNMEASURABLE','BORDERLINE_MEASUREMENT','SPEC_REFERENCE_CONFLICT'}
QUALITY_FEATURES = ('outer_box_fraction','hole_outer_fraction','metal_foreground_fraction')


class Capture:
    """Read arrays at the original v2 call sites, without replacing any pixels."""
    mask = None
    residual = None
    components = None

    def __getattr__(self, name):
        return getattr(cv2,name)

    def morphologyEx(self, image, operation, kernel):
        output = cv2.morphologyEx(image,operation,kernel)
        if operation == cv2.MORPH_CLOSE:
            self.mask = output
        return output

    def connectedComponentsWithStats(self, image, connectivity):
        self.residual = image
        self.components = cv2.connectedComponentsWithStats(image,connectivity=connectivity)
        return self.components


def reference(native, frame, raw, counts):
    capture = Capture()
    foreground = bind(v2.foreground_conservation,cv2=capture)
    process = bind(v2.RepairedSizeBackend.process_observations,foreground_conservation=foreground)
    result = process(native,frame,raw,counts)
    fg = result['inspection']['foreground']
    if capture.components is not None:
        _,_,stats,_ = capture.components
        recorded = [(r['xmin'],r['ymin'],r['xmax']-r['xmin'],r['ymax']-r['ymin'],r['area_pixels'])
                    for r in fg['residual_regions']]
        reconstructed = [tuple(map(int,r)) for r in stats[1:] if r[4]>=fg['parameters']['minimum_area']]
        assert recorded == reconstructed
    return result,capture


def rect(obj, shape, original, *, inward=False):
    scale = np.array([shape[1]/original[1],shape[0]/original[0]])
    low,high = np.array([obj[k] for k in BOX]).reshape(2,2)*scale
    lo = np.ceil(low) if inward else np.floor(low)
    hi = np.floor(high) if inward else np.ceil(high)
    x1,y1 = np.maximum(0,lo).astype(int)
    x2,y2 = np.minimum(shape[::-1],hi).astype(int)
    return np.s_[y1:y2,x1:x2]


def project(mask, roi, original, output):
    plane = np.zeros(original,np.uint8)
    plane[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width] = mask
    # INTER_AREA computes support over a reduced pixel; partial cells stay unexplained.
    return cv2.resize(plane.astype(np.float32),output[::-1],interpolation=cv2.INTER_AREA)


@dataclass
class LocalEvidence:
    reason: str
    features: dict
    metal: np.ndarray | None = None
    aperture: np.ndarray | None = None
    ownership: np.ndarray | None = None
    peers: np.ndarray | None = None
    dimensions: dict | None = None
    c5_reason: str = 'NOT_AVAILABLE'


def size_gate(measurement, offsets, bands, specs):
    if not measurement or measurement['status']!='MEASURED_CANDIDATE':
        return {},'C5_UNMEASURABLE'
    m = deepcopy(measurement)
    diagnostics = m['diagnostics']
    values = (min(diagnostics['outer']['axes_mm'])+offsets[0],
              max(diagnostics['inner']['axes_mm'])+offsets[1])
    dims = ('outer_diameter','inner_diameter')
    for key,value in zip(dims,values,strict=True):
        m['dimensions'][key]['mm_estimate'] = value
    status,_,intervals = v2.assess(m,5,bands,specs)
    result = dict(zip(dims,values)) | {'local_intervals':intervals}
    if status!='WITHIN_DEVELOPMENT_BAND':
        return result,status
    for dim in dims:
        a,b = intervals[dim]['local_repeatability_interval_mm']
        rule = bands['5'][dim]
        if a<rule['min_mm'] or b>rule['max_mm']:
            return result,'C5_ACCEPTANCE_EDGE'
    return result,'C5_SUPPORTS_FROZEN_BANDS'


def evidence(original, capture, masks, obj, objects, settings, native, offsets, roi_config):
    roi,outer,hole = masks
    target = Roi.from_box([obj[k] for k in BOX],original[::-1],roi_config['side'],roi_config['padding'])
    if roi!=target or any(m.shape!=(roi.height,roi.width) for m in (outer,hole)):
        return LocalEvidence('ROI_COORDINATE_MISMATCH',{})
    if capture.mask is None:
        return LocalEvidence('FROZEN_BACKGROUND_UNUSABLE',{})
    if any(cv2.connectedComponents(m.astype(np.uint8),connectivity=8)[0]!=2 for m in (outer,hole)):
        return LocalEvidence('EMPTY_OR_FRAGMENTED_COMPONENT',{})
    e = analyze_masks(roi,outer,hole,obj,native.calibration['px_per_mm'],settings,
                      native.selection['selected']['5']['parameters'],True)
    if e.foreground_reason:
        return LocalEvidence(e.foreground_reason,{'box_boundary_ownership':e.owned_fraction})
    shape = capture.mask.shape
    owner = np.zeros(shape,bool)
    owner[rect(obj,shape,original,inward=True)] = True
    peers = np.zeros(shape,bool)
    for peer in objects:
        if peer['detection_id']!=obj['detection_id']:
            peers[rect(peer,shape,original)] = True
    outer_projection = project(outer,roi,original,shape)
    aperture = project(hole,roi,original,shape)>0
    core = (outer_projection>=1-1e-6)&~aperture
    permitted = core & owner & ~peers
    count = int(permitted.sum())
    outer_count = int(outer.sum())
    box_area = (obj['xmax']-obj['xmin'])*(obj['ymax']-obj['ymin'])
    values = dict(outer_box_fraction=float(outer_count/box_area),
                  hole_outer_fraction=float(hole.sum()/outer_count),
                  metal_foreground_fraction=float((permitted & (capture.mask!=0)).sum()/max(1,count)),
                  box_boundary_ownership=e.owned_fraction,
                  peer_overlap=int(np.count_nonzero((outer_projection>0)&peers)))
    dimensions,c5_status = size_gate(e.measurement,offsets,native.selection['bands'],
                                     next(x for x in native.specifications if x['class_id']==5))
    reason = ('NO_OWNED_METAL' if not count else 'PEER_INTERSECTION' if values['peer_overlap'] else
              'HOLE_BOUNDARY_OPEN' if np.any(cv2.dilate(hole,np.ones((3,3),np.uint8)) & (1-outer)) else '')
    return LocalEvidence(reason,values,permitted,aperture,owner,peers,dimensions,c5_status)


def quality(e, limits):
    if e.reason:
        return e.reason
    checks = [f for f,(a,b) in limits.items() if not a<=e.features[f]<=b]
    return 'DEVELOPMENT_QUALITY_ENVELOPE:'+'|'.join(checks) if checks else ''


def explain(capture, e, minimum_area):
    """Only original threshold-positive, owned metal may be marked explained."""
    residual = capture.residual.astype(bool)
    labelled = capture.components[1]
    stats = capture.components[2]
    removable = e.metal & residual
    remaining = residual & ~removable
    protected = ~e.ownership | e.aperture | e.peers
    preserved = []
    regions = []
    for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<minimum_area:
            continue
        ys,xs = np.s_[y:y+h,x:x+w]
        piece = labelled[ys,xs]==idx
        unmatched = remaining[ys,xs] & piece
        n = int(unmatched.sum())
        edge = int((unmatched & protected[ys,xs]).sum())
        if n>=minimum_area or edge:
            preserved.append(idx)
        regions.append(dict(component=idx,box=[int(x),int(y),int(w),int(h)],original_px=int(area),
                            explained_px=int(area)-n,remaining_px=n,nonlocal_or_protected_px=edge))
    _,_,after_stats,_ = cv2.connectedComponentsWithStats(remaining.astype(np.uint8),connectivity=8)
    significant = [list(map(int,r)) for r in after_stats[1:] if r[4]>=minimum_area]
    return dict(total_pixels=int(residual.sum()),explained_pixels=int(removable.sum()),
                outside_box_px=int((remaining & ~e.ownership).sum()),
                hole_residual_px=int((remaining & e.aperture).sum()),
                retained_original_components=preserved,remaining_components=significant,
                regions=regions,clear=not preserved and not significant)


def candidate(native, baseline, target, e, explanation, mode, limits):
    review = baseline['inspection']
    foreground = review['foreground']
    # Every unsuccessful call returns exactly the existing frozen judgment.
    def fallback(reason):
        return baseline,reason

    if baseline['status']!='REVIEW' or baseline['non_catalogue_count'] or any(baseline['difference'].values()):
        return fallback('PROTECTED_ORIGINAL_DECISION')
    if not review['calibration_compatible'] or not foreground.get('background_usable',False):
        return fallback('FROZEN_BACKGROUND_OR_CALIBRATION')
    if why := quality(e,limits):
        return fallback(why)
    if not explanation['clear']:
        return fallback('ORIGINAL_RESIDUAL_STILL_UNEXPLAINED')
    target_prefix = f"object {target['detection_id']}:"
    known = {'UNMATCHED_FOREGROUND',f'{target_prefix} NO_TRUSTED_GEOMETRIC_SUPPORT'}
    problems = {p.strip() for p in foreground['reason'].split(';') if p.strip()}
    if not problems or not problems <= known:
        return fallback('OTHER_FROZEN_FOREGROUND_CHECK')
    if mode=='F3' and e.c5_reason!='C5_SUPPORTS_FROZEN_BANDS':
        return fallback(e.c5_reason)
    updated = deepcopy(baseline)
    ins = updated['inspection']
    original_size = next(o['size_evidence'] for o in baseline['objects'] if o['detection_id']==target['detection_id'])
    def repaired_own_size(reason):
        return (mode=='F3' and original_size['conclusion'] in UNCERTAIN
                and reason==f"{target_prefix} {original_size.get('reason') or original_size['conclusion']} {original_size['details']}")
    ins['review_reasons'] = [r for r in review['review_reasons']
                             if r!=foreground['reason'] and not repaired_own_size(r)]
    ins['foreground'].update(counts_complete=True,reason='',research_auxiliary=True)
    return native.rejudge(updated,baseline['expected_counts']),'LOCAL_EXPLANATION_APPLIED'
