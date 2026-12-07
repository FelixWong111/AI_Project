"""Shared ROI mask measurements and quality checks for the independent experiment."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
sys.path.append(str(HERE.parent/'geometry_assisted_recovery/scripts'))
from recovery import BOX, descriptors, overlaps, tight_bounds
from src.stage3.unet.dataset import LABELS, target_masks
from scripts.stage3.unet.v002_evaluate import largest_outline

FIELDS=('box_fill','child_fraction','aspect')


def rasterize(row,roi):
    arrays,_=target_masks(row,roi)
    labels=('washer_outer','washer_inner') if row['family'].endswith('washer') else ('screw_outer','screw_shaft')
    return tuple(roi.unletterbox(arrays[LABELS.index(key)]) for key in labels)


def local_box(obj,roi):
    return np.array([obj[k] for k in BOX],float)-[roi.left,roi.top,roi.left,roi.top]


def polygon_metrics(outer,child,box):
    out=descriptors(outer,child,box)
    for key,contour in [('outer',outer),('child',child)]:
        points=contour.astype(np.float32)
        lengths=sorted(cv2.fitEllipse(points)[1]) if len(points)>=5 else [None,None]
        out.update({key+'_area':cv2.contourArea(points),key+'_perimeter':cv2.arcLength(points,True),
                    key+'_minor_axis':lengths[0],key+'_major_axis':lengths[1]})
    return out


def metrics(outer,child,box,cid):
    outer,child=(x.astype(np.uint8) for x in (outer,child))
    outside=(outer==0)&(child!=0)
    metal=outer&(1-child) if cid==5 else outer
    _,hierarchy=cv2.findContours(metal,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    result=dict(outer_components=cv2.connectedComponents(outer,connectivity=8)[0]-1,
                child_components=cv2.connectedComponents(child,connectivity=8)[0]-1,
                hole_count=int(np.count_nonzero(hierarchy[0,:,3]>=0)) if hierarchy is not None else 0,
                roi_clipped=bool(outer[0].any() or outer[-1].any() or outer[:,0].any() or outer[:,-1].any()),
                child_outside_px=int(outside.sum()))
    try:
        a,_=largest_outline(outer)
        b,_=largest_outline(child)
        result.update(polygon_metrics(a,b,box))
        ok=(a>=[box[0]-2,box[1]-2])&(a<=[box[2]+2,box[3]+2])
        result['boundary_box_ownership']=float(ok.all(axis=1).mean())
    except (ValueError,cv2.error):
        result['contour_error']='DEGENERATE_OR_MISSING'
    return result


def quality_gate(roi,outer,child,obj,peers,limits=None,values=None):
    cid=obj['class_id']
    m=metrics(outer,child,local_box(obj,roi),cid) if values is None else values
    if m.get('contour_error') or m['outer_components']!=1 or m['child_components']!=1:
        return 'EMPTY_FRAGMENTED_OR_DEGENERATE'
    if m['roi_clipped'] or m['boundary_box_ownership']<.98:
        return 'ROI_CLIPPED_OR_OUTSIDE_BOX'
    if cid==5 and (m['hole_count']!=1 or m['child_outside_px']
                   or np.any(cv2.dilate(child,np.ones((3,3),np.uint8)) & (1-outer))):
        return 'INVALID_APERTURE'
    for peer in peers:
        if peer['detection_id']!=obj['detection_id'] and overlaps(obj,peer):
            sl=tight_bounds(local_box(peer,roi),outer.shape,outer.shape,strict=False)
            if np.any(outer[sl]):
                return 'PEER_INTERSECTION'
    if limits is not None:
        bad=[key for key,(a,b) in limits.items() if not a<=m[key]<=b]
        if bad:
            return 'RASTER_ENVELOPE:'+'|'.join(bad)
    return ''
