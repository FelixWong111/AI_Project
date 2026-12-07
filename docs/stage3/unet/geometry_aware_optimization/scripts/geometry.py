"""Fixed geometric variants. Fit-dependent offsets are applied by the matrix."""
import cv2
import numpy as np

from scripts.stage3.oracle_contours import sections
from scripts.stage3.unet.s2_screw_refinement.refinement import (
    UncertainGeometry, axis_from_mask, body_edges, endpoint,
)
from scripts.stage3.unet.v002_evaluate import largest_outline

L,D,O,I='underhead_length','thread_major_diameter','outer_diameter','inner_diameter'
METHODS={
    'W1':('C0','W1-B','W1-C-major','W1-C-minor','W1-C-area','W1-D-major','W1-D-minor','W1-D-area'),
    'W2':('C0','W2-B','W2-C-major','W2-C-minor','W2-C-area','W2-D-major','W2-D-minor','W2-D-area'),
    'S1':('C0','S1-A-axis','S1-A-edge','S1-A-consensus','S1-B-pose','S1-C-edge-pose'),
    'S2':('C0','S2-B-mean','S2-B-median','S2-B-trim','S2-B-P85','S2-B-middle-P90',
          'S2-C-crest','S2-D-pose','S2-E-crest-pose'),
}


def entry(value=None,status='MEASURED',reason='',line=None):
    return dict(value=float(value) if value is not None else None,status=status,reason=reason,
                line=np.asarray(line).tolist() if line is not None else None)


def ellipse_candidates(direct):
    diag=direct['diagnostics']
    result={}
    extras={}
    for kind,module in [('outer','W1'),('inner','W2')]:
        g=diag[kind]
        lo,hi=sorted(g['axes_mm'])
        extras[kind]=g
        result[module]={
            module+'-C-major':entry(hi),
            module+'-C-minor':entry(lo),
            module+'-C-area':entry(np.sqrt(lo*hi))}
    extras['center_offset_mm']=diag['center_offset_mm']
    return result,extras


def screw_candidates(gray,roi,outer_mask,shaft_mask,direct,scale,protocol,settings):
    scale=float(np.mean(scale))
    axis=axis_from_mask(direct,roi)
    outer=largest_outline(outer_mask)[0]
    shaft=largest_outline(shaft_mask)[0]
    projected=axis.project(shaft)
    # Intersect axial center lanes with the closed shaft contour. Robust caps
    # exclude extrema that occur only off center.
    limits=np.linspace(-protocol['endpoint_center_lanes_fraction'],
                       protocol['endpoint_center_lanes_fraction'],9)*axis.width
    crosses=[a for a in sections(projected[:,::-1],limits) if len(a)==2]
    endpoints=np.median(np.array(crosses),axis=0) if len(crosses)>=5 else None
    s1={'S1-A-axis':entry((endpoints[1]-endpoints[0])/scale,line=axis.xy(endpoints,[0,0]))
        if endpoints is not None else entry(status='UNMEASURABLE',reason='AXIAL_LANES_INCOMPLETE')}
    tooth=np.asarray(direct['diagnostics']['diameters_mm'],float)
    mid=tooth[len(tooth)//4:-len(tooth)//4]
    sorted_w=np.sort(tooth)
    cut=len(tooth)//10
    s2=dict(zip(METHODS['S2'][1:6],map(entry,[np.mean(tooth),np.median(tooth),
                                     np.mean(sorted_w[cut:-cut]),np.quantile(tooth,.85),np.quantile(mid,.9)])))
    trace={'mask_sections_mm':tooth.tolist(),
           'mask_sections_axial_mm':direct['diagnostics']['axial_positions_mm'],
           'axis_xy':axis.axial.tolist(),'pose':'NOT_ESTIMABLE'}
    crest=None
    try:
        crest,middle,_=body_edges(gray,axis,shaft,settings,trace)
        u,a,b=crest['u'],crest['left'],crest['right']
        s2['S2-C-crest']=entry(crest['diameter']/scale,line=axis.xy([u,u],[a,b]))
    except (UncertainGeometry,cv2.error) as exc:
        s2['S2-C-crest']=entry(status='UNMEASURABLE',reason=str(exc))
    try:
        width=crest['diameter'] if crest else axis.width
        middle=middle if crest else 0.
        start=endpoint(gray,axis,outer,0.,middle,width,True,settings,trace)
        tip=endpoint(gray,axis,outer,axis.length,middle,width,False,settings,trace)
        if tip<=start:
            raise UncertainGeometry('INVALID_ENDPOINT_ORDER')
        s1['S1-A-edge']=entry((tip-start)/scale,line=axis.xy([start,tip],[middle,middle]))
        tolerance=protocol['endpoint_consensus_max_grid_pixels']*axis.grid
        if endpoints is not None and np.max(np.abs([start,tip]-endpoints)) <= tolerance:
            p=(endpoints+[start,tip])/2
            s1['S1-A-consensus']=entry((p[1]-p[0])/scale,line=axis.xy(p,[middle,middle]))
        else:
            s1['S1-A-consensus']=entry(status='UNMEASURABLE',reason='AXIAL_AND_RAW_EDGE_DISAGREE')
    except (UncertainGeometry,cv2.error) as exc:
        s1['S1-A-edge']=s1['S1-A-consensus']=entry(status='UNMEASURABLE',reason=str(exc))
    for key,base in [('S1-B-pose',None),('S1-C-edge-pose',s1['S1-A-edge']),
                     ('S2-D-pose',None),('S2-E-crest-pose',s2['S2-C-crest'])]:
        dim=L if key.startswith('S1') else D
        fallback=base['value'] if base and base['value'] is not None else direct['dimensions'][dim]['mm_estimate']
        (s1 if dim==L else s2)[key]=entry(fallback,'NOT_ESTIMABLE',
                                          'OUT_OF_PLANE_POSE_UNOBSERVABLE; PROJECTION_RETAINED')
    return {'S1':s1,'S2':s2},trace
