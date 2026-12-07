"""Isolated Stage 3 measurement fallback for an unresolved ID5 ROI."""
import copy
from types import FunctionType, MethodType

import cv2
import numpy as np

from src.models.baseline3 import size_repaired as v2
from src.p06_geometry import dimension


RETRY_REASONS = {
    'ELLIPSE_SUPPORT_DEGENERATE', 'INNER_HOLE_NOT_UNAMBIGUOUS',
    'CIRCULAR_EDGE_ANGULAR_COVERAGE_LOW', 'ANNULAR_OUTER_BOUNDARY_NOT_RESOLVED',
    'INNER_OUTER_CIRCULAR_EDGES_NOT_RESOLVED', 'CIRCULAR_EDGE_SUPPORT_TOO_SMALL',
    'CIRCULAR_EDGE_IRREGULAR',
}


def _ellipse(points):
    try:
        center, diameters, angle = cv2.fitEllipse(points.astype(np.float32))
    except cv2.error:
        return None
    axes = np.array(diameters) / 2
    if min(axes) <= 0 or not np.isfinite([*center, *axes, angle]).all():
        return None
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return np.array(center), axes, rotation


def _coordinates(points, model):
    center, axes, rotation = model
    return ((points - center) @ rotation) / axes


def _residual(points, model):
    return abs(np.linalg.norm(_coordinates(points, model), axis=1) - 1) * min(model[1])


def fit_edge(points, ray_ids, center, radius, rng, cfg, robust=True):
    """Rank ellipse hypotheses by angular support, then refit observed inliers."""
    if len(points) < cfg['minimum_rays']:
        return None
    tolerance = max(2., radius * cfg['inlier_fraction'])
    best = None
    # Eight samples overdetermine the five-parameter ellipse.
    samples = [points]
    if robust:
        samples += [points[rng.choice(len(points), 8, replace=False)] for _ in range(cfg['trials'])]
    for subset in samples:
        model = _ellipse(subset)
        if model is None:
            continue
        c, axes, _ = model
        if min(axes) / max(axes) < cfg['axis_ratio'] or np.linalg.norm(c - center) > .23 * radius:
            continue
        errors = _residual(points, model)
        keep = errors <= tolerance if robust else np.ones(len(points), dtype=bool)
        if keep.sum() < cfg['minimum_rays']:
            continue
        angles = _coordinates(points[keep], model)
        bins = np.floor(np.mod(np.arctan2(angles[:, 1], angles[:, 0]), 2*np.pi) * 24/(2*np.pi))
        coverage = len(set(bins))
        score = (coverage, int(keep.sum()), -float(np.median(errors[keep])))
        if best is None or score > best[0]:
            best = score, keep
    if best is None:
        return None
    keep = best[1]
    model = _ellipse(points[keep])
    if model is None:
        return None
    errors = _residual(points, model)
    keep = errors <= tolerance if robust else np.ones(len(points), dtype=bool)
    if keep.sum() < cfg['minimum_rays']:
        return None
    if np.linalg.norm(model[0] - center) > .23 * radius or min(model[1])/max(model[1]) < cfg['axis_ratio']:
        return None
    angles = _coordinates(points[keep], model)
    bins = np.unique(np.floor(np.mod(np.arctan2(angles[:, 1], angles[:, 0]), 2*np.pi) * 24/(2*np.pi)))
    rms = float(np.sqrt(np.mean(errors[keep]**2)))
    if len(bins) < cfg['minimum_sectors'] or max(np.diff(np.r_[bins, bins[0]+24])) > 5 or rms > tolerance:
        return None
    # Fit independent interleaved angular samples to check diameter stability.
    diameters = []
    for parity in (0, 1):
        half = points[keep & (ray_ids % 2 == parity)]
        if len(half) < 8 or (replica := _ellipse(half)) is None:
            return None
        diameters.append(2 * max(replica[1]))
    spread = abs(diameters[0] - diameters[1])
    if spread > max(3., .035 * max(model[1]) * 2):
        return None
    return model, keep, rms, len(bins), spread


def verify_washer(image, scale, target_box, excluded_boxes, cfg, robust=True):
    """Return measured evidence and diagnostics, without reading size bands."""
    diagnostics = {}
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 10:
        return None, dict(reason='EMPTY_OR_INVALID_ROI')
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or min(scale) <= 0 or not np.isclose(*scale):
        return None, dict(reason='UNSUPPORTED_CALIBRATION')
    h, w = image.shape[:2]
    x1, y1, x2, y2 = target_box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return None, dict(reason='INVALID_TARGET_BOX')
    center = np.array([(x1+x2)/2, (y1+y2)/2])
    radius = max(x2-x1, y2-y1)/2
    if radius < 15:
        return None, dict(reason='INSUFFICIENT_RESOLUTION')
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.2).astype(np.float32)
    theta = np.arange(cfg['rays']) * 2*np.pi/cfg['rays']
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    radii = np.arange(int(radius*1.22) + 1)
    grid = center + directions[:, None, :] * radii[None, :, None]
    gx, gy = grid[:, :, 0], grid[:, :, 1]
    valid = (gx >= 2) & (gx < w-2) & (gy >= 2) & (gy < h-2)
    for a, b, c, d in excluded_boxes:
        valid &= ~((gx >= a-2) & (gx <= c+2) & (gy >= b-2) & (gy <= d+2))
    values = cv2.remap(gray, gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR)
    offset = max(2, min(6, round(radius*.025)))
    before, after = values[:, :-2*offset], values[:, 2*offset:]
    response = after - before
    allowed = valid[:, 2*offset:] & valid[:, :-2*offset] & valid[:, offset:-offset]
    radial_positions = radii[offset:-offset] / radius
    fits = {}
    rng = np.random.default_rng(cfg['seed'])
    # Metal can be lighter or darker than the backdrop, even within a
    # single ring. Rank gradients by contrast and which side resembles
    # the observed backdrop, rather than assuming dark metal.
    background = np.nanmedian(np.where(valid[:, -8:], values[:, -8:], np.nan))
    if not np.isfinite(background):
        return None, dict(reason='NO_LOCAL_BACKGROUND_REFERENCE')
    for name, limits in [('outer', (.78, 1.17)), ('inner', (.12, .69))]:
        background_side = after if name=='outer' else before
        window = allowed & (radial_positions >= limits[0]) & (radial_positions <= limits[1])
        score = np.where(window, abs(response) - .65*abs(background_side-background), -np.inf)
        peaks = score.argmax(axis=1)
        rays = np.flatnonzero(score[np.arange(len(peaks)), peaks] >= cfg['minimum_contrast'])
        points = grid[rays, peaks[rays]+offset]
        points_key = name+'_candidates_xy'
        diagnostics[points_key] = points.tolist()
        fit = fit_edge(points, rays, center, radius, rng, cfg, robust)
        if fit is None:
            diagnostics['reason'] = name.upper()+'_EDGE_CONSENSUS_INSUFFICIENT'
            return None, diagnostics
        model, keep, rms, sectors, spread = fit
        fits[name] = fit
        diagnostics[name] = dict(center_xy=model[0].tolist(), semi_axes_px=model[1].tolist(),
            angle_deg=float(np.degrees(np.arctan2(model[2][1,0], model[2][0,0]))),
            rms_px=rms, angular_sectors=sectors, support_fraction=float(keep.mean()),
            diameter_repeatability_px=spread, inliers_xy=points[keep].tolist())
    oc, oa, orn = fits['outer'][0]
    ic, ia, irn = fits['inner'][0]
    # Verify nesting, ring width, consistency of eccentricity and centre.
    u = directions
    inner_vectors = u / np.linalg.norm((u @ irn)/ia,axis=1)[:,None]
    outer_vectors = u / np.linalg.norm((u @ orn)/oa,axis=1)[:,None]
    inner_boundary = ic + inner_vectors
    outer_boundary = oc + outer_vectors
    hole_background = ic + .55*inner_vectors
    outside_background = oc + 1.10*outer_vectors
    annulus = (outer_boundary + inner_boundary) / 2
    if (np.linalg.norm(ic-oc) > .12*max(oa) or
            not .12 < max(ia)/max(oa) < .70 or
            abs(min(oa)/max(oa)-min(ia)/max(ia)) > .13 or
            np.max(np.linalg.norm(_coordinates(inner_boundary, fits['outer'][0]), axis=1)) > .82 or
            np.any(outer_boundary < 1) or np.any(outer_boundary >= [w-1,h-1])):
        return None, dict(diagnostics, reason='ANNULUS_GEOMETRY_INCONSISTENT')

    def samples(points):
        return cv2.remap(gray, points[:,0,None].astype(np.float32), points[:,1,None].astype(np.float32),
                         cv2.INTER_LINEAR).ravel()

    usable = np.ones(len(u), dtype=bool)
    for points in (hole_background, outside_background, annulus):
        px, py = points.T
        usable &= (px>=1) & (px<w-1) & (py>=1) & (py<h-1)
        for a,b,c,d in excluded_boxes:
            usable &= ~((px>=a) & (px<=c) & (py>=b) & (py<=d))
    hole, outside, metal = (samples(p)[usable] for p in (hole_background, outside_background, annulus))
    if len(hole) < cfg['minimum_rays'] or np.mean((abs(hole-metal) > 6) & (abs(outside-metal) > 6) &
            (abs(hole-outside) <= cfg['max_background_difference'])) < .55:
        return None, dict(diagnostics, reason='APERTURE_BACKGROUND_EVIDENCE_INSUFFICIENT')
    dims = {}
    for name, (model, _, rms, _, _) in fits.items():
        c, axes, rotation = model
        axis = int(np.argmax(axes))
        vector = axes[axis]*rotation[:,axis]
        dims[name+'_diameter'] = dimension(c-vector, c+vector, scale)
        diagnostics[name+'_ellipse_rms_fraction'] = rms / min(axes)
    outer = dims['outer_diameter']['mm_estimate']
    inner = dims['inner_diameter']['mm_estimate']
    uncertainty = max(2., *(max(f[2]*2, f[4]) for f in fits.values())) / scale[0]
    diagnostics.update(reason='', diameter_ratio=inner/outer, projected_ring_width_mm=(outer-inner)/2,
        quality_valid_for_rejection=True, measurement_uncertainty_mm=float(uncertainty))
    # Keep observed arc inliers for the existing foreground support routine.
    contours = [diagnostics[name]['inliers_xy'] for name in ('outer','inner')]
    return dict(status='MEASURED_CANDIDATE', reason='', class_id=5, dimensions=dims,
        contours_xy=contours, dimension_status={key:dict(status='CANDIDATE',reason='') for key in dims},
        diagnostics=diagnostics, scale_px_per_mm=scale.tolist(),
        scope='washer secondary projected geometry; provisional millimetres'), diagnostics


def isolated_binding(function, **bindings):
    """Use an instance-local function namespace; leave the imported module intact."""
    clone = FunctionType(function.__code__, {**function.__globals__, **bindings},
                         function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def install(backend, config, robust=True):
    """Opt-in only, on a freshly loaded experimental backend instance."""
    native = backend.native
    if type(native) is not v2.RepairedSizeBackend:
        raise TypeError('Expected the exact frozen v2 backend')
    if not config['enabled']:
        return backend

    def process_observations(self, frame, raw, expected_counts, *, measurement_cache=None):
        frozen = v2.RepairedSizeBackend.process_observations
        if measurement_cache is not None:
            return frozen(self, frame, raw, expected_counts, measurement_cache=measurement_cache)
        # Frozen v2 visits non-ID0 detections in order and calls measure once per
        # eligible object. Keep this state frame-local even during concurrent runs.
        objects = iter(o for o in raw['objects'] if o['class_id'] != 0)
        recovered_ids = set()

        def staged_measure(image, class_id, scale, parameters, *, target_box, excluded_boxes):
            obj = next(objects)
            if obj['class_id'] != class_id:
                raise RuntimeError('Frozen v2 measurement call order changed')
            old = v2.measure_object(image, class_id, scale, parameters,
                target_box=target_box, excluded_boxes=excluded_boxes)
            reasons = set(old['reason'].split(';'))
            if class_id != 5 or old['status'] != 'UNMEASURABLE' or not reasons <= RETRY_REASONS:
                return old
            new, evidence = verify_washer(image, scale, target_box, excluded_boxes, config, robust)
            if new is not None:
                recovered_ids.add(obj['detection_id'])
            chosen = new if new is not None else old
            chosen['diagnostics']['washer_secondary'] = dict(
                original_reason=old['reason'], usable_measurement=new is not None,
                target_box=target_box, roi_size=[image.shape[1],image.shape[0]], evidence=copy.deepcopy(evidence))
            return chosen

        def protected_foreground(provider, image, observation, supports):
            result = v2.foreground_conservation(provider, image, observation, supports)
            if recovered_ids:
                original_supports = {i:shape for i,shape in supports.items() if i not in recovered_ids}
                original = v2.foreground_conservation(provider, image, observation, original_supports)
                # Preserve the reference's ambiguity/rejection decision for
                # previously measured objects. New shapes still affect REVIEW.
                combined = set(original.get('ambiguous_detection_ids',[]))
                combined.update(recovered_ids.intersection(result.get('ambiguous_detection_ids',[])))
                result['ambiguous_detection_ids'] = sorted(combined)
            return result

        isolated = isolated_binding(frozen, measure_object=staged_measure, foreground_conservation=protected_foreground)
        return isolated(self, frame, raw, expected_counts)

    native.process_observations = MethodType(process_observations, native)
    backend.metadata['experimental_washer_verification'] = dict(config=config, robust=robust)
    return backend
