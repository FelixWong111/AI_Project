"""Raw-pixel screw metrology guided by a frozen segmentation."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.p06_geometry import dimension


class UncertainGeometry(ValueError):
    pass


@dataclass
class Axis:
    origin: np.ndarray
    axial: np.ndarray
    normal: np.ndarray
    length: float
    width: float
    grid: float

    def xy(self, u, v):
        return self.origin + np.asarray(u)[..., None]*self.axial + np.asarray(v)[..., None]*self.normal

    def project(self, contour):
        return (np.asarray(contour)-self.origin)@np.column_stack((self.axial, self.normal))


def axis_from_mask(direct, roi):
    start, end = np.asarray(direct['dimensions']['underhead_length']['line_xy'])
    length = float(np.linalg.norm(end-start))
    width = float(direct['dimensions']['thread_major_diameter']['pixels'])
    axial = (end-start)/length
    grid = max(roi.width/roi.dw, roi.height/roi.dh)
    if width < 12 or length < 1.2*width:
        raise UncertainGeometry('SHAFT_SEED_TOO_SMALL')
    return Axis(start, axial, np.array([-axial[1], axial[0]]), length, width, grid)


def remap(gray, locations):
    test = (locations >= 0) & (locations < np.array(gray.shape[::-1])-1)
    if not test.all():
        raise UncertainGeometry('EDGE_WINDOW_OUTSIDE_IMAGE_ROI')
    return cv2.remap(gray, locations[..., 0].astype(np.float32),
                     locations[..., 1].astype(np.float32), cv2.INTER_LINEAR)


def projected_bounds(contour, axial):
    """Intersect the seed contour with each section, without fitting its width."""
    from scripts.stage3.oracle_contours import sections
    crossings = list(sections(contour, axial))
    if any(len(c) < 2 for c in crossings):
        raise UncertainGeometry('MASK_SHAFT_SECTION_MISSING')
    return np.array([(c[0], c[-1]) for c in crossings])


def edge_peaks(profile, polarity, threshold):
    smooth = cv2.GaussianBlur(profile.astype(np.float32, copy=False), (7, 1), 1.25)
    derivative = polarity*np.gradient(smooth, axis=1)
    peaks = np.zeros(profile.shape, bool)
    peaks[:, 1:-1] = ((derivative[:, 1:-1] >= threshold) &
                      (derivative[:, 1:-1] >= derivative[:, :-2]) &
                      (derivative[:, 1:-1] > derivative[:, 2:]))
    return smooth, derivative, peaks


def refine_peak(derivative, index):
    a, b, c = derivative[index-1:index+2]
    curvature = a-2*b+c
    return index if curvature >= -1e-6 else index+float(np.clip(.5*(a-c)/curvature, -.5, .5))


def body_edges(gray, axis, shaft, settings, trace):
    stations = axis.length*np.linspace(.24, .77, settings['body_sections'])
    bounds = projected_bounds(axis.project(shaft), stations)
    half = int(np.ceil(np.abs(bounds).max() + max(.60*axis.width, 4*axis.grid, 24)))
    transverse = np.arange(-half, half+1)
    profiles = remap(gray, axis.xy(stations[:, None], transverse[None, :]))
    found = []
    # Far outside bands provide an independent brightness and uniformity check.
    setback = max(5, round(.08*axis.width))
    far_n = max(8, round(.18*axis.width))
    inside_n = max(4, round(.08*axis.width))
    shift = max(2.6*axis.grid, .29*axis.width)
    outward_limit = max(1.35*axis.grid, .10*axis.width)
    for j, side in enumerate((-1, 1)):
        sm, dp, peaks = edge_peaks(profiles, side, settings['minimum_gradient'])
        bg = np.median(sm[:, :far_n] if side < 0 else sm[:, -far_n:], axis=1)
        chosen = {}
        for i, indices in enumerate(peaks):
            best = None
            displacement = transverse-bounds[i, j]
            travel = (np.abs(displacement) <= shift) & (side*displacement <= outward_limit)
            for k in np.flatnonzero(indices & travel):
                oi = k+side*np.arange(setback, setback+far_n)
                ii = k-side*np.arange(3, 3+inside_n)
                if min(oi.min(), ii.min()) < 0 or max(oi.max(), ii.max()) >= len(transverse):
                    continue
                outside, inside = sm[i, oi], sm[i, ii]
                contrast = float(np.median(outside)-np.median(inside))
                if (contrast < settings['minimum_contrast'] or
                        np.mean(np.abs(outside-bg[i])) > max(15., .28*contrast)):
                    continue
                step = float(sm[i, k+3*side]-sm[i, k-3*side])
                if step < .50*contrast:
                    continue
                cost = dp[i, k] / (1+.35*abs(transverse[k]-bounds[i, j])/shift)
                if best is None or cost > best[0]:
                    best = (cost, float(transverse[0]+refine_peak(dp[i], k)), contrast)
            if best:
                chosen[i] = best[1:]
        found.append(chosen)
    pairs = []
    pairs_by_index = {}
    for i in sorted(found[0].keys() & found[1].keys()):
        l, cl = found[0][i]
        r, cr = found[1][i]
        width = r-l
        if .52*axis.width < width < 1.48*axis.width and abs((r+l-bounds[i].sum())/2) < .32*axis.width:
            pair = dict(u=float(stations[i]), left=l, right=r, diameter=width,
                        contrast_left=cl, contrast_right=cr)
            pairs_by_index[i] = pair
            pairs.append(pair)
    trace['cross_sections'] = [dict(u=float(u), seed_left=float(bounds[i, 0]),
                                    seed_right=float(bounds[i, 1]), edge_pair=pairs_by_index.get(i))
                               for i, u in enumerate(stations)]
    bands = [sum(i in pairs_by_index for i in group) for group in np.array_split(np.arange(len(stations)), 3)]
    trace['section_support_by_third'] = bands
    trace['median_diameter_shift_by_third_px'] = [
        float(np.median([pairs_by_index[i]['diameter']-(bounds[i,1]-bounds[i,0])
                         for i in group if i in pairs_by_index])) if count else None
        for group, count in zip(np.array_split(np.arange(len(stations)), 3), bands)
    ]
    if (len(pairs) < settings['minimum_section_fraction']*len(stations) or
            min(bands) < settings['minimum_span_sections']):
        raise UncertainGeometry('TWO_SIDED_THREAD_SUPPORT_INCOMPLETE')
    widths = np.array([p['diameter'] for p in pairs])
    q10, q90 = np.percentile(widths, [10, 90])
    envelope = float(np.percentile(widths, settings['crest_percentile']))
    trace.update(width_p10_px=float(q10), width_p90_px=float(q90),
                 diameter_shift_px=float(q90-axis.width))
    if (q90-q10)/q90 > settings['max_width_spread']:
        raise UncertainGeometry('THREAD_EDGE_ENVELOPE_UNSTABLE')
    if abs(q90-axis.width) > max(2.5*axis.grid, settings['max_diameter_shift_fraction']*axis.width):
        raise UncertainGeometry('THREAD_EDGE_AND_MASK_CONFLICT')
    trace['robust_crest_px'] = envelope
    representative = min(pairs, key=lambda p: abs(p['diameter']-envelope))
    middle = float(np.median([(p['left']+p['right'])/2 for p in pairs]))
    return representative, middle, max(2., float(np.median(abs(widths-np.median(widths)))*1.4826))


def endpoint(gray, axis, outer, position, middle, width, shoulder, settings, trace):
    label = 'shoulder' if shoulder else 'tip'
    outer_axial = axis.project(outer)[:, 0]
    radius = max(3.5*axis.grid, width*(.90 if shoulder else .42), 12)
    if shoulder:
        # Stay inside the head-side silhouette and allow the image to move the
        # seed by more than one network pixel.
        start = max(position-radius, float(outer_axial.min())+.12*width)
        lanes = middle + width*np.r_[np.linspace(-.77, -.54, 7), np.linspace(.54, .77, 7)]
    else:
        start = position-radius
        lanes = middle + width*np.linspace(-.31, .31, 15)
    axial = np.arange(np.floor(start), np.ceil(position+radius)+1)
    profiles = remap(gray, axis.xy(axial[None, :], lanes[:, None]))
    smooth, gradients, peaks = edge_peaks(profiles, 1, settings['minimum_gradient'])
    outside_n = max(8, round(.22*width))
    inside_n = max(6, round(.11*width))
    gap = max(3, round(.05*width))
    matches = []
    for i, lane_peaks in enumerate(peaks):
        for k in np.flatnonzero(lane_peaks):
            if k < gap+inside_n or k+gap+outside_n >= len(axial):
                continue
            inside = smooth[i, k-gap-inside_n:k-gap]
            outside = smooth[i, k+gap:k+gap+outside_n]
            contrast = float(np.median(outside)-np.median(inside))
            if (contrast < settings['minimum_contrast'] or
                    np.mean(np.abs(outside-np.median(outside))) > max(12., .35*contrast) or
                    smooth[i, k+3]-smooth[i, k-3] < .35*contrast):
                continue
            matches.append((i, float(axial[0]+refine_peak(gradients[i], k)), float(gradients[i, k])))
    span = max(3., .075*width)
    clusters = []
    for _, center, _ in matches:
        # At most one response per lane may support a transition.
        by_lane = {}
        for lane, u, power in matches:
            if abs(u-center) <= span*.5 and (lane not in by_lane or power > by_lane[lane][1]):
                by_lane[lane] = (u, power)
        n = len(by_lane)
        if n < settings['endpoint_min_lanes']:
            continue
        if shoulder and min(sum(i < 7 for i in by_lane), sum(i >= 7 for i in by_lane)) < settings['endpoint_min_side_lanes']:
            continue
        estimate = float(np.median([p[0] for p in by_lane.values()]))
        score = n*float(np.median([p[1] for p in by_lane.values()]))/(1+.40*abs(estimate-position)/radius)
        clusters.append((score, estimate, sorted(by_lane), [float(lanes[i]) for i in sorted(by_lane)]))
    if not clusters:
        trace[label] = dict(mask_position=float(position), window=[float(axial[0]), float(axial[-1])],
                            supported_candidates=len(matches))
        raise UncertainGeometry(f'{label.upper()}_IMAGE_EDGE_UNSUPPORTED')
    best = max(clusters)
    trace[label] = dict(mask_position=float(position), edge_position=best[1], supporting_lanes=best[2],
                        scan_lanes=best[3], edge_score=best[0], window=[float(axial[0]), float(axial[-1])])
    # Two comparable but spatially distinct transitions cannot confirm an endpoint.
    if any(abs(g[1]-best[1]) > 2*span and g[0] >= .88*best[0] for g in clusters):
        raise UncertainGeometry(f'{label.upper()}_EDGE_TRANSITION_AMBIGUOUS')
    return best[1]


def refine(gray, roi, outer, shaft, direct, scale, settings, frozen=None):
    """Return full v2-style evidence or an explicit geometry-quality failure."""
    trace = {}
    try:
        axis = axis_from_mask(direct, roi)
        trace['axis_xy'] = axis.axial.tolist()
        selected, middle, residual = body_edges(gray, axis, shaft, settings, trace)
        shoulder = endpoint(gray, axis, outer, 0., middle, selected['diameter'], True, settings, trace)
        tip = endpoint(gray, axis, outer, axis.length, middle, selected['diameter'], False, settings, trace)
        allowed_shift = max(5*axis.grid, .60*axis.width)
        if tip-shoulder <= 0 or abs(tip-shoulder-axis.length) > 1.55*allowed_shift:
            raise UncertainGeometry('AXIAL_EDGE_AND_MASK_CONFLICT')
        dims = {'underhead_length': dimension(axis.xy(shoulder, middle), axis.xy(tip, middle), scale),
                'thread_major_diameter': dimension(axis.xy(selected['u'], selected['left']),
                                                   axis.xy(selected['u'], selected['right']), scale)}
        comparisons = {}
        for name, frac in [('underhead_length', settings['max_frozen_length_shift_fraction']),
                           ('thread_major_diameter', settings['max_frozen_width_shift_fraction'])]:
            prior = (frozen or {}).get('dimensions', {}).get(name)
            if prior is not None:
                comparisons[name] = dict(delta_px=dims[name]['pixels']-prior['pixels'],
                                          limit_px=max(3*axis.grid, frac*prior['pixels']))
        trace['frozen_method_comparison'] = comparisons
        if any(abs(x['delta_px']) > x['limit_px'] for x in comparisons.values()):
            raise UncertainGeometry('FROZEN_AND_REFINED_GEOMETRY_CONFLICT')
        diag = dict(quality_valid_for_rejection=True, measurement_uncertainty_mm=residual/float(np.mean(scale)),
                    axis_xy=trace['axis_xy'], underhead_method='paired flank-edge consensus at head and tip',
                    diameter_method=f"P{settings['crest_percentile']} of repeated image-supported exterior edge pairs")
        return dict(status='MEASURED_CANDIDATE', dimensions=dims, reason='', diagnostics=diag), trace
    except (UncertainGeometry, cv2.error) as exc:
        return dict(status='UNMEASURABLE', dimensions={}, reason=str(exc),
                    diagnostics=dict(quality_valid_for_rejection=False)), trace
