"""Audit frozen foreground residual and explain only attributable pixels."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parent/'inner_hole_optimization/scripts'))
from inner_hole import BOX
from recovery import tight_bounds

MODES=('R0','R1','R2','R3','R4')
RESIDUAL_REASONS={'UNMATCHED_FOREGROUND','PREEXISTING_RESIDUAL_COMPONENT_REMAINS'}
REGIONS=('A_METAL','B_OUTER_EDGE','C_APERTURE','D_INNER_EDGE_METAL',
         'E_OTHER_IN_TARGET_BOX','F_PEER_BOX','G_OUTSIDE_ALL_BOXES')


def plane(mask,roi,shape,original):
    full=np.zeros(original,np.uint8)
    full[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=mask
    return cv2.resize(full,shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)


def box_plane(box,shape,original,strict):
    mask=np.zeros(shape,bool)
    mask[tight_bounds([box[k] for k in BOX],shape,original,strict=strict)]=True
    return mask


def distances(region):
    return cv2.distanceTransform((~region).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


@dataclass
class Regions:
    owner: np.ndarray
    peer: np.ndarray
    outer: np.ndarray
    hole: np.ndarray
    metal: np.ndarray
    outer_distance: np.ndarray
    hole_distance: np.ndarray
    peer_distance: np.ndarray


def build_regions(shape,original,obj,peers,masks):
    roi,o,h=masks
    owner=box_plane(obj,shape,original,True)
    peer=np.zeros(shape,bool)
    for box in peers:
        if box['detection_id']!=obj['detection_id']:
            peer|=box_plane(box,shape,original,False)
    outer,hole=(plane(m,roi,shape,original) for m in (o,h))
    metal=outer & ~hole & owner & ~peer
    return Regions(owner,peer,outer,hole,metal,
                   distances(outer)+distances(~outer),distances(hole),distances(peer))


def spatial_labels(r,band):
    out=np.full(r.outer.shape,6,np.uint8)
    out[r.owner]=4
    out[(r.outer_distance<=max(1.,band))&r.owner]=1
    out[r.metal]=0
    out[r.metal & (r.outer_distance<=max(1.,band))]=1
    out[r.metal & (r.hole_distance<=max(1.,band))]=3
    out[r.hole&r.owner]=2
    out[r.peer]=5
    return out


def photometry(provider,frame,fg):
    size=(provider.width,provider.height)
    gray=cv2.cvtColor(cv2.resize(frame,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    illumination=np.einsum('ijk,k->ij',provider.basis,np.asarray(fg['illumination_coefficients']))
    corrected=np.clip(gray.astype(np.float32)-illumination,0,255).astype(np.uint8)
    signed=corrected.astype(np.float32)-provider.gray
    gradient=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    texture=np.abs(cv2.Laplacian(gray,cv2.CV_32F))
    return gray,signed,gradient,texture


def describe(mask,regions,photo,band,components=None):
    labels=spatial_labels(regions,band)
    _,cc,stats,centroid=components if components is not None else cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    gray,delta,edge,texture=photo
    rows=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        region=np.s_[y:y+h,x:x+w]
        m=cc[region]==i
        select=lambda z:z[region][m]
        k=np.bincount(select(labels),minlength=len(REGIONS))
        intersection=int(select(regions.metal).sum())
        rows.append(dict(component=i,x=int(x),y=int(y),width=int(w),height=int(h),area=int(area),
                         center_x=float(centroid[i,0]),center_y=float(centroid[i,1]),aspect=float(w/h),
                         metal_intersection=intersection,metal_iou=intersection/(int(regions.metal.sum())+int(area)-intersection),
                         outer_distance_min=float(select(regions.outer_distance).min()),
                         peer_distance_min=(float(select(regions.peer_distance).min()) if regions.peer.any() else None),
                         mean_gray=float(select(gray).mean()),mean_abs_g01_difference=float(np.abs(select(delta)).mean()),
                         mean_signed_difference=float(select(delta).mean()),mean_edge=float(select(edge).mean()),
                         mean_local_texture=float(select(texture).mean()),**dict(zip(REGIONS,map(int,k),strict=True))))
    return rows,labels


def explain(mode,original,lineage,regions,photo,profile):
    """Return a disjoint partition and per-pixel rule IDs."""
    raw=original.astype(bool)
    allowed=regions.owner & ~regions.peer & ~regions.hole
    _,delta,edge,_=photo
    r1=raw & regions.metal
    # Outer transitions need both luminance polarity and local observed edge
    # evidence. Membership of a detection box alone conveys no support.
    r2=raw & allowed & ~regions.outer & (regions.outer_distance<=profile['band_px']) & (
        (profile['polarity']*delta>=profile['minimum_abs_diff']) & (edge>=profile['min_gradient']))
    _,labels,stats,_=lineage
    core=np.bincount(labels[regions.metal],minlength=len(stats))
    peer=np.bincount(labels[regions.peer],minlength=len(stats))
    inside=np.divide(core, np.maximum(stats[:,4],1))
    attributable=(inside>=profile['min_core_fraction']) & (peer==0)
    attributable[0]=False
    lineage_ok=attributable[labels]
    # Completely independent qualifying residual components never inherit
    # support merely because they are close to the contour.
    _,cc,current,_=cv2.connectedComponentsWithStats(raw.astype(np.uint8),connectivity=8)
    existing_core=np.bincount(cc[r1],minlength=len(current))
    any_inner_or_peer=np.bincount(cc[regions.hole|regions.peer|~regions.owner],minlength=len(current))
    bounded=(current[:,4]<profile['component_min_area']) | (existing_core>0)
    bounded[0]=False
    eligible=(any_inner_or_peer==0) & bounded
    core_evidence=r1 & lineage_ok
    edge_evidence=r2 & lineage_ok & eligible[cc]
    rules=np.zeros(raw.shape,np.uint8)
    if mode in ('R1','R2','R4'):
        rules[core_evidence]=1
    if mode in ('R2','R4'):
        rules[edge_evidence]=2
    if mode=='R3':
        rules[core_evidence & eligible[cc]]=3
    if mode=='R4':
        # Components provide an additional veto for combined evidence.
        rules[~eligible[cc]]=0
    explained=rules!=0
    remaining=raw & ~explained
    assert not (explained & ~allowed).any()
    assert not (explained & remaining).any() and np.array_equal(raw,explained|remaining)
    return explained,remaining,rules


def residual_failures(remaining,lineage,threshold):
    _,_,stats,_=cv2.connectedComponentsWithStats(remaining.astype(np.uint8),connectivity=8)
    regions=[]
    for x,y,w,h,area in stats[1:]:
        if area>=threshold:
            regions.append(dict(xmin=int(x),ymin=int(y),xmax=int(x+w),ymax=int(y+h),
                                area_pixels=int(area),reason='UNMATCHED_FOREGROUND'))
    labels=lineage[1]
    original=lineage[2]
    counts=np.bincount(labels[remaining],minlength=len(original))
    carry=[i for i in range(1,len(original)) if original[i,4]>=threshold and counts[i]>=threshold]
    return regions,carry


def update_verdict(native,result,remaining,lineage,threshold):
    if (result['status']!='REVIEW' or result['non_catalogue_count']
            or any(result['difference'].values())):
        return result
    v=deepcopy(result)
    ins=v['inspection']
    fg=ins['foreground']
    allowed=fg.get('background_usable',False) and ins.get('calibration_compatible',False)
    if not allowed:
        return result
    before=fg['reason']
    parts=[s.strip() for s in before.split(';') if s.strip() and s.strip() not in RESIDUAL_REASONS]
    regions,carry=residual_failures(remaining,lineage,threshold)
    if regions:
        parts.append('UNMATCHED_FOREGROUND')
    elif carry:
        parts.append('PREEXISTING_RESIDUAL_COMPONENT_REMAINS')
    updated='; '.join(parts)
    fg.update(reason=updated,counts_complete=not parts,residual_regions=regions,
              retained_original_residual_groups=carry,unexplained_foreground_pixels=sum(r['area_pixels'] for r in regions))
    ins['review_reasons']=[r for r in ins['review_reasons'] if r!=before]
    if updated:
        ins['review_reasons'].append(updated)
    return native.rejudge(v,result['expected_counts'])
