"""Research adapter for restoring per-object geometry before the frozen foreground check."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from scripts.stage3.evaluate_geometry_oracle import bind
from src.improvements.unet_system_ablation import BOX, analyze_masks
from src.models.baseline3 import size_repaired as v2
from src.models.baseline3.geometry_repair import screw_exterior, MeasurementFailure
from scripts.stage3.unet.v002_evaluate import largest_outline
from src.stage3.unet.dataset import Roi

DIMS = {5: ('outer_diameter','inner_diameter'),
        1: ('underhead_length','thread_major_diameter')}
FAMILIES={1,2,3,5}
INVALID={'UNMEASURABLE','BORDERLINE_MEASUREMENT','SPEC_REFERENCE_CONFLICT','AMBIGUOUS_INSTANCE_SUPPORT'}


def dimension_keys(cid):
    return DIMS[5 if cid==5 else 1]


def contains(outer,child):
    return np.all((child==0)|(outer!=0))


def tight_bounds(box,shape,original,strict=True):
    scale=np.asarray(shape[::-1])/original[::-1]
    a,b=np.asarray(box).reshape(2,2)*scale
    lo,hi=(np.ceil(a),np.floor(b)) if strict else (np.floor(a),np.ceil(b))
    x,y=np.clip(lo,0,shape[::-1]).astype(int)
    xx,yy=np.clip(hi,0,shape[::-1]).astype(int)
    return np.s_[y:yy,x:xx]


def descriptors(outer,child,box):
    x1,y1,x2,y2=box
    x,y,w,h=cv2.boundingRect(outer.astype(np.float32))
    area=cv2.contourArea(outer.astype(np.float32))
    hull=cv2.contourArea(cv2.convexHull(outer.astype(np.float32)))
    return dict(box_fill=area/((x2-x1)*(y2-y1)),child_fraction=cv2.contourArea(child.astype(np.float32))/area,
                aspect=min(w,h)/max(w,h),solidity=area/hull)


def missing(m):
    return not m or m['status']!='MEASURED_CANDIDATE' or not m['contours_xy']


def targets(raw,result,baseline,mode):
    if (result['status']!='REVIEW' or result['non_catalogue_count']
        or any(result['difference'].values()) or not result['inspection']['calibration_compatible']):
        return []
    if not result['inspection']['foreground'].get('background_usable',False):
        return []
    objects={o['detection_id']:o for o in result['objects']}
    return [o for o in raw['objects'] if o['class_id'] in FAMILIES
            and objects[o['detection_id']]['class_id'] in FAMILIES
            and (mode=='C' or missing(baseline.get(o['detection_id'])))]


@dataclass
class Evidence:
    reason: str
    raw: dict | None = None
    business: dict | None = None
    outer: np.ndarray | None = None
    child: np.ndarray | None = None
    shape_features: dict | None = None
    source: str = ''


def overlaps(a,b):
    return all(a[k]<b[l] and b[k]<a[l] for k,l in [('xmin','xmax'),('ymin','ymax')])


def geometry_evidence(native,frame,masks,obj,peers,settings,network,frozen):
    roi,outer_mask,child_mask=masks
    cid=obj['class_id']
    box=[obj[k] for k in BOX]
    h,w=frame.shape[:2]
    if roi!=Roi.from_box(box,(w,h),network['side'],network['padding']) or any(
            m.shape!=(roi.height,roi.width) for m in (outer_mask,child_mask)):
        return Evidence('ROI_COORDINATE_MISMATCH')
    if cid==5 and (not contains(outer_mask,child_mask)
                   or np.any(cv2.dilate(child_mask,np.ones((3,3),np.uint8)) & (1-outer_mask))):
        return Evidence('OPEN_OR_UNCONTAINED_APERTURE')
    if any(cv2.connectedComponents(m.astype(np.uint8),connectivity=8)[0]!=2 for m in (outer_mask,child_mask)):
        return Evidence('EMPTY_OR_FRAGMENTED_MASK')
    scale=native.calibration['px_per_mm']
    params=native.selection['selected']['5' if cid==5 else '1']['parameters']
    output=analyze_masks(roi,outer_mask,child_mask,obj,scale,settings,params,True)
    if output.foreground_reason or output.size_reason:
        return Evidence(output.foreground_reason or output.size_reason,raw=output.measurement)
    outer,_=largest_outline(outer_mask)
    child,_=largest_outline(child_mask)
    local_box=np.asarray(box)-[roi.left,roi.top,roi.left,roi.top]
    features=descriptors(outer,child,local_box)
    if violations:=[k for k,(a,b) in frozen['shape'][str(cid)].items() if not a<=features[k]<=b]:
        return Evidence('POLYGON_SHAPE_ENVELOPE:'+'|'.join(violations),raw=output.measurement,
                        shape_features=features)
    if cid!=5 and not contains(outer_mask,child_mask):
        # Compare the paired tiny boundary allowance derived on approved polygons.
        leaking=float(((child_mask!=0)&(outer_mask==0)).sum()/child_mask.sum())
        if leaking>frozen['shaft_outside_fraction']:
            return Evidence('SHAFT_OUTSIDE_BODY',raw=output.measurement,shape_features=features)
    for peer in peers:
        if peer['detection_id']==obj['detection_id'] or not overlaps(obj,peer):
            continue
        local=[peer[k]-delta for k,delta in zip(BOX,[roi.left,roi.top,roi.left,roi.top])]
        sl=tight_bounds(local,outer_mask.shape,outer_mask.shape,strict=False)
        if np.any(outer_mask[sl]):
            return Evidence('PEER_MASK_INTERSECTION',raw=output.measurement,shape_features=features)
    raw=output.measurement
    measured=deepcopy(raw)
    source='C5_ORIGINAL_BANDS'
    if cid==5:
        for dim,axis,delta in zip(dimension_keys(cid),('outer','inner'),frozen['offsets'],strict=True):
            x=raw['diagnostics'][axis]['axes_mm']
            measured['dimensions'][dim]['mm_estimate']=(min(x) if axis=='outer' else max(x))+delta
            # Update the segment itself for the corrected projected estimate.
            points=np.array(measured['dimensions'][dim]['line_xy'],float)
            center=points.mean(axis=0)
            q=measured['dimensions'][dim]['mm_estimate']/raw['dimensions'][dim]['mm_estimate']
            if axis=='outer':
                a=(points[1]-points[0])/scale
                a=np.array([-a[1],a[0]])/np.linalg.norm(a)
                points=center+np.array([-a,a])*measured['dimensions'][dim]['mm_estimate']/2*scale
            else:
                points=center+(points-center)*q
            measured['dimensions'][dim].update(line_xy=points.tolist(),pixels=float(np.linalg.norm(points[1]-points[0])))
    else:
        try:
            crop=frame[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]
            dimensions,q=screw_exterior(outer.astype(np.int32).reshape(-1,1,2),
                                         cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),np.asarray(scale))
        except MeasurementFailure as exc:
            return Evidence('SCREW_EXTERIOR:'+str(exc),raw=raw,shape_features=features)
        ext=dict(status='MEASURED_CANDIDATE',dimensions=dimensions,diagnostics=q)
        if disagreement(raw,ext,cid,frozen['agreement']):
            return Evidence('SCREW_MASK_EXTERIOR_CONFLICT',raw=raw,shape_features=features)
        measured.update(dimensions=dimensions,diagnostics=q)
        source='SCREW_MASK_SEEDED_V2_EXTERIOR'
    return Evidence('',raw,measured,outer+[roi.left,roi.top],child+[roi.left,roi.top],features,source)


def uncertainty(measurement,dim):
    q=measurement['diagnostics']
    value=measurement['dimensions'][dim]['mm_estimate']
    return max(q.get('measurement_uncertainty_mm',0.),q.get(dim.split('_')[0]+'_ellipse_rms_fraction',0.)*value)


def disagreement(first,second,cid,allowance):
    result=[]
    for dim in dimension_keys(cid):
        x,y=(m['dimensions'][dim]['mm_estimate'] for m in (first,second))
        bound=allowance[dim]+uncertainty(first,dim)+uncertainty(second,dim)
        if abs(x-y)>bound:
            result.append(dim)
    return result


def supports_band(native,e,cid):
    if e.reason:
        return e.reason
    bands=native.selection['bands']
    spec=next(s for s in native.specifications if s['class_id']==cid)
    state,_,ranges=v2.assess(e.business,cid,bands,spec)
    if state!='WITHIN_DEVELOPMENT_BAND':
        return state
    for dim in dimension_keys(cid):
        lo,hi=ranges[dim]['local_repeatability_interval_mm']
        b=bands[str(cid)][dim]
        if lo<b['min_mm'] or hi>b['max_mm']:
            return 'MEASUREMENT_INTERVAL_TOUCHES_BAND'
    return ''


def native_measurement(e,obj,network_roi):
    x1,y1,x2,y2=(obj[k] for k in BOX)
    pad=max(24,round(max(x2-x1,y2-y1)*.35))
    origin=np.array([max(0,int(x1)-pad),max(0,int(y1)-pad)])
    offset=np.array([network_roi.left,network_roi.top])-origin
    m=deepcopy(e.business)
    m['contours_xy']=[(e.outer-origin).tolist()]
    m['diagnostics']['research_source']=e.source
    for value in m['dimensions'].values():
        value['line_xy']=(np.asarray(value['line_xy'])+offset).tolist()
    return m


class SupportCapture:
    """Preserve the original foreground operator and adapt only new geometry rasterization."""
    def __init__(self,raw,original,topology=None):
        self.objects=raw['objects']
        self.original=original
        self.topology=topology or {}
        self.index=0
        self.supports={}
        self.expanded={}
        self.mask=self.residual=self.components=None

    def __getattr__(self,key):
        return getattr(cv2,key)

    def morphologyEx(self,image,op,kernel):
        answer=cv2.morphologyEx(image,op,kernel)
        if op==cv2.MORPH_CLOSE:
            self.mask=answer
        return answer

    def fillPoly(self,image,polygons,color):
        obj=self.objects[self.index]
        e=self.topology.get(obj['detection_id'])
        if e is None:
            return cv2.fillPoly(image,polygons,color)
        scale=np.asarray(image.shape[::-1])/self.original[::-1]
        edge=np.rint(e.outer*scale).astype(np.int32)
        cv2.fillPoly(image,[edge],1)
        image &= self.scope(image.shape,obj,e)
        return image

    def scope(self,shape,obj,e):
        scope=np.zeros(shape,np.uint8)
        scope[tight_bounds([obj[k] for k in BOX],shape,self.original)]=1
        for peer in self.objects:
            if peer['detection_id']!=obj['detection_id']:
                scope[tight_bounds([peer[k] for k in BOX],shape,self.original,strict=False)]=0
        if obj['class_id']==5:
            scale=np.asarray(shape[::-1])/self.original[::-1]
            cv2.fillPoly(scope,[np.rint(e.child*scale).astype(np.int32)],0)
        return scope

    def dilate(self,image,kernel):
        obj=self.objects[self.index]
        key=obj['detection_id']
        self.index+=1
        e=self.topology.get(key)
        self.supports[key]=image
        grown=cv2.dilate(image,kernel)
        self.expanded[key]=grown if e is None else grown&self.scope(image.shape,obj,e)
        return self.expanded[key]

    def connectedComponentsWithStats(self,image,connectivity):
        self.residual=image
        self.components=cv2.connectedComponentsWithStats(image,connectivity=connectivity)
        return self.components


def preserve_fragments(prior,current,result,threshold):
    if prior.components is None or current.components is None:
        return result
    stats=prior.components[2]
    labels=prior.components[1]
    total=np.bincount(labels[current.residual!=0],minlength=len(stats))
    fragments=[int(i) for i in range(1,len(stats)) if stats[i,4]>=threshold and total[i]>=threshold]
    if fragments and result['counts_complete']:
        result.update(counts_complete=False,reason='PREEXISTING_RESIDUAL_COMPONENT_REMAINS')
    return result|{'retained_original_residual_groups':fragments}


def execute(native,frame,raw,counts,measurements=None,topology=None,prior=None):
    capture=SupportCapture(raw,frame.shape[:2],topology)
    records={}
    phase=dict(legacy_measure_ms=0.,original_foreground_ms=0.)
    ids=iter(o['detection_id'] for o in raw['objects'] if o['class_id']!=0)

    def measure(*args,**kwargs):
        start=perf_counter()
        m=v2.measure_object(*args,**kwargs)
        records[next(ids)]=deepcopy(m)
        phase['legacy_measure_ms']+=(perf_counter()-start)*1000
        return m

    def foreground(provider,image,observations,supports):
        start=perf_counter()
        result=bind(v2.foreground_conservation,cv2=capture)(provider,image,observations,supports)
        if capture.mask is not None:
            assert capture.index==len(raw['objects'])
        if prior is not None:
            assert np.array_equal(capture.mask,prior.mask)
            result=preserve_fragments(prior,capture,result,provider.config['parameters']['minimum_area'])
        phase['original_foreground_ms']+=(perf_counter()-start)*1000
        return result

    process=bind(v2.RepairedSizeBackend.process_observations,measure_object=measure,foreground_conservation=foreground)
    result=process(native,frame,raw,counts,measurement_cache=measurements)
    return result,capture,records,phase
