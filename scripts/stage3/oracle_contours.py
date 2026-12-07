"""Offline-only measurement of P03's observed polygons in original pixels."""
import cv2
import numpy as np

from src.p06_geometry import DEFAULT_PARAMETERS, dimension


LABELS = {'washer_outer', 'washer_inner', 'screw_outer', 'screw_shaft'}


def normalized_label(label):
    return label.strip().lower().replace(' ', '_').replace('-', '_')


def rectangle(shape):
    points = np.asarray(shape['points'], dtype=float)
    return (*points.min(axis=0), *points.max(axis=0))


def associate(shape, tasks, rectangles, frame_size):
    """Associate only an unambiguous task with >=98% vertices inside its box."""
    label = normalized_label(shape['label'])
    points = np.asarray(shape['points'], dtype=float)
    kind = shape['shape_type']
    if (label not in LABELS or kind not in ('polygon', 'linestrip') or
            points.ndim != 2 or points.shape[1] != 2 or
            len(points) < (3 if kind == 'polygon' else 2) or not np.isfinite(points).all() or
            (points < 0).any() or (points >= frame_size).any()):
        raise ValueError('Invalid contour label, shape, or pixel coordinates')
    matches = []
    for task in tasks:
        if label.startswith('washer_') != task['target_id'].startswith('W'):
            continue
        box = rectangles[int(task['labelme_rectangle_number']) - 1]
        if shape.get('group_id') is not None and box.get('group_id') not in (None, shape['group_id']):
            continue
        l,t,r,b = rectangle(box)
        if np.mean(((points >= [l-2,t-2]) & (points <= [r+2,b+2])).all(axis=1)) >= .98:
            matches.append(task['target_id'])
    if len(matches) != 1:
        raise ValueError(f'Ambiguous contour ownership: {matches}')
    if kind == 'polygon':
        # Reject non-adjacent crossing edges before rasterization.
        n = len(points)
        for i in range(n):
            a, b = points[i], points[(i+1) % n]
            for j in range(i+2, n if i else n-1):
                c, d = points[j], points[(j+1) % n]
                cross = lambda u,v: u[0]*v[1]-u[1]*v[0]
                if cross(b-a,c-a)*cross(b-a,d-a)<0 and cross(d-c,a-c)*cross(d-c,b-c)<0:
                    raise ValueError('Self-intersecting polygon')
        if cv2.contourArea(points.astype(np.float32)) <= 0:
            raise ValueError('Degenerate polygon')
    return matches[0], label, kind, points


def create_masks(outer, inner, washer):
    """Build crop-local masks with the washer aperture left empty."""
    lo = np.floor(np.minimum(outer.min(axis=0), inner.min(axis=0))).astype(int)-1
    hi = np.ceil(np.maximum(outer.max(axis=0), inner.max(axis=0))).astype(int)+2
    shape = tuple((hi-lo)[::-1])
    masks = [np.zeros(shape, np.uint8) for _ in range(2)]
    for mask, polygon in zip(masks, (outer, inner)):
        cv2.fillPoly(mask,[np.rint(polygon-lo).astype(np.int32)],1)
    outside = float((masks[1] & (1-masks[0])).sum()/max(1,masks[1].sum()))
    if outside > (.0 if washer else .02):
        raise ValueError(f'Inner/shaft extends beyond outer contour: {outside:.4f}')
    visible = masks[0] & (1-masks[1]) if washer else masks[0]
    return lo, visible, masks[1], outside


def ellipse(points, scale):
    """Use frozen v2's visible major axis convention, with observed residuals."""
    (cx,cy),(a,b),angle = cv2.fitEllipse((points/scale).astype(np.float32))
    center = np.array([cx,cy])
    axes = np.array([a,b])/2
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    major = int(np.argmax(axes))
    offset = rotation[:,major]*axes[major]
    normalized = ((points/scale-center)@rotation)/axes
    residual = np.linalg.norm(normalized,axis=1)-1
    angles = np.mod(np.arctan2(normalized[:,1],normalized[:,0]),2*np.pi)
    rms = float(np.sqrt(np.mean(residual**2)))
    return dimension((center-offset)*scale,(center+offset)*scale,scale), dict(
        center_mm=center.tolist(), axes_mm=(2*axes).tolist(), axis_ratio=float(min(axes)/max(axes)),
        rms_fraction=rms, occupied_angle_sectors=len(set(np.floor(angles/(2*np.pi)*24))))


def sections(points, locations):
    """Intersect closed polygon segments with cross-sections in axial coordinates."""
    a = points
    b = np.roll(points,-1,axis=0)
    for loc in locations:
        crossing = ((a[:,0] <= loc) & (loc < b[:,0])) | ((b[:,0] <= loc) & (loc < a[:,0]))
        aa,bb = a[crossing],b[crossing]
        fraction = (loc-aa[:,0])/(bb[:,0]-aa[:,0])
        yield np.sort(aa[:,1]+fraction*(bb[:,1]-aa[:,1]))


def measure(outer, inner, scale, washer, params):
    params = dict(DEFAULT_PARAMETERS, **params)
    scale = np.asarray(scale, dtype=float)
    origin, whole_mask, region_mask, outside = create_masks(outer,inner,washer)
    quality = dict(containment_outside_fraction=outside, scope='projected photo dimensions, no caliper truth')
    floor = 2/float(np.mean(scale))
    if washer:
        outer_dim, outer_fit = ellipse(outer,scale)
        inner_dim, inner_fit = ellipse(inner,scale)
        ratio = inner_dim['mm_estimate']/outer_dim['mm_estimate']
        center_distance = np.linalg.norm(np.subtract(outer_fit['center_mm'],inner_fit['center_mm']))
        reliable = (all(f['axis_ratio'] >= params['circle_axis_ratio'] and
                        f['rms_fraction'] < params['circle_residual_fraction'] for f in (outer_fit,inner_fit))
                    and .12 < ratio < .70 and center_distance < .12*outer_dim['mm_estimate']/2)
        dims = dict(outer_diameter=outer_dim,inner_diameter=inner_dim)
        quality.update(outer=outer_fit,inner=inner_fit,diameter_ratio=ratio,center_offset_mm=float(center_distance),
            outer_area_px2=float(cv2.contourArea(outer.astype(np.float32))),
            inner_area_px2=float(cv2.contourArea(inner.astype(np.float32))),
            projected_ring_width_mm=(outer_dim['mm_estimate']-inner_dim['mm_estimate'])/2,
            outer_ellipse_rms_fraction=outer_fit['rms_fraction'],inner_ellipse_rms_fraction=inner_fit['rms_fraction'])
        uncertainty = floor
    else:
        yy,xx = np.nonzero(region_mask)
        coords = (np.c_[xx,yy]+origin)/scale
        center = coords.mean(axis=0)
        axis = np.linalg.eigh(np.cov(coords.T))[1][:,-1]
        normal = np.array([-axis[1],axis[0]])
        rotation = np.column_stack((axis,normal))
        local = (inner/scale-center)@rotation
        outside_local = (outer/scale-center)@rotation
        shoulder,tip = np.min(local[:,0]),np.max(local[:,0])
        span = tip-shoulder
        extra = [shoulder-outside_local[:,0].min(),outside_local[:,0].max()-tip]
        locations = shoulder+span*np.linspace(.25,.78,80)
        profile = [(float(loc),float(s[0]),float(s[-1])) for loc,s in zip(locations,sections(local,locations)) if len(s)==2]
        if len(profile)<60:
            raise ValueError('Less than 60 unambiguous shaft cross-sections')
        widths = np.array([hi-lo for _,lo,hi in profile])
        envelope = np.quantile(widths,.9)
        pos,left,right = min(profile,key=lambda p:abs(p[2]-p[1]-envelope))
        mid = np.median([(lo+hi)/2 for _,lo,hi in profile])
        def xy(u,v):
            return (center+rotation@np.array([u,v]))*scale
        if extra[1] > extra[0]:
            shoulder,tip = tip,shoulder
        dims = dict(underhead_length=dimension(xy(shoulder,mid),xy(tip,mid),scale),
                    thread_major_diameter=dimension(xy(pos,left),xy(pos,right),scale))
        spread = (np.quantile(widths,.9)-np.quantile(widths,.1))/envelope
        reliable = max(extra)>2*floor and spread < .30
        uncertainty = max(floor,float(np.median(abs(widths-np.median(widths)))*1.4826))
        quality.update(axis_xy=axis.tolist(), axial_head_and_tip_excess_mm=list(map(float,extra)),
            diameters_mm=widths.tolist(), axial_positions_mm=[p[0] for p in profile],
            diameter_p10_mm=float(np.quantile(widths,.1)),diameter_p90_mm=float(envelope),
            diameter_spread_fraction=float(spread), diameter_line_xy=[xy(pos,left).tolist(),xy(pos,right).tolist()],
            underhead_method='PCA of shaft area, shaft contour axial endpoints with head-side orientation verified by outer silhouette')
    quality.update(quality_valid_for_rejection=bool(reliable),measurement_uncertainty_mm=uncertainty)
    reason = '' if reliable else 'MANUAL_CONTOUR_GEOMETRY_UNRELIABLE'
    result = dict(status='MEASURED_CANDIDATE' if reliable else 'UNMEASURABLE',reason=reason,
        dimensions=dims,diagnostics=quality,contours_xy=[],scope='human contour diagnostic only')
    return result,(origin,whole_mask,region_mask)
