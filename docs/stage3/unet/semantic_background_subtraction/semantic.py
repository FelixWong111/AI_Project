"""Experimental washer aperture background handling on the native foreground grid."""
import cv2
import numpy as np

from residual import box_plane, plane, update_verdict


def sites(shape, original, target, objects, masks):
    roi, outer_crop, hole_crop = masks
    outer = plane(outer_crop, roi, shape, original)
    hole = plane(hole_crop, roi, shape, original)
    owner = box_plane(target, shape, original, True)
    neighbors = np.zeros(shape, bool)
    for obj in objects:
        if obj['detection_id'] != target['detection_id']:
            neighbors |= box_plane(obj, shape, original, False)
    if not hole.any() or np.any(hole & (~outer | ~owner | neighbors)):
        return None
    return hole, owner, neighbors


def interior(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def local_photometry(provider, frame, foreground, mask, owner, neighbors, threshold):
    """Build local estimates from inliers outside all boxes and frozen foreground."""
    x, y, w, h = cv2.boundingRect(owner.astype(np.uint8))
    pad = max(w, h)
    tile = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    ref = provider.gray[tile].astype(np.float32)
    gray = cv2.cvtColor(cv2.resize(frame, (provider.width, provider.height),
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[tile]
    light = np.einsum('ijk,k->ij', provider.basis[tile], foreground['illumination_coefficients'])
    observed = np.clip(gray - light, 0, 255).astype(np.uint8).astype(np.float32)
    delta = observed - ref
    clean = ~(owner[tile] | neighbors[tile] | mask[tile]) & (np.abs(delta) < threshold)
    clean &= (ref > threshold) & (observed > 0) & (observed < 255)
    if int(clean.sum()) < max(30, w * h):
        return None
    return tile, ref, delta, float(np.median(delta[clean])), float(np.median(observed[clean] / ref[clean]))


def compensation(photo, strategy):
    _, ref, delta, offset, gain = photo
    correction = offset if strategy == 'offset' else ref * (gain - 1)
    return delta - correction


def exclusion(mode, hole, radius, photo, strategy, threshold):
    if mode == 'P1':
        return hole
    if mode == 'P2':
        return interior(hole, radius)
    if mode != 'P3':
        raise ValueError(mode)
    allowed = np.zeros_like(hole)
    if photo is not None:
        tile = photo[0]
        allowed[tile] = hole[tile] & (np.abs(compensation(photo, strategy)) < threshold)
    return allowed


def judge(native, result, residual, qualifier, lineage, minimum):
    removed = residual & qualifier
    if not removed.any():
        return result, residual, removed
    remaining = residual & ~removed
    return update_verdict(native, result, remaining, lineage, minimum), remaining, removed
