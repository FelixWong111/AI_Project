"""Independent hole-channel inference and evidence checks."""
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[3]
CAL=HERE.parent/'quality_gate_calibration'
sys.path.insert(0,str(CAL/'scripts'))
from quality import local_box, metrics, quality_gate, rasterize, BOX
from src.stage3.unet.dataset import Roi, normalized
from scripts.stage3.unet.v002_evaluate import largest_outline

METHODS=('H0','H1','H2','H3','H4','H5')
GRID=(.35,.40,.45,.50,.55,.60,.65)


def predict(study, frame, obj, side=192, enhanced=False):
    from PIL import Image
    box=[obj[k] for k in BOX]
    roi=Roi.from_box(box,frame.shape[1::-1],side,study.config['padding'])
    # Resize the exact crop with the existing RGB/letterbox API.
    rgb=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    padded=roi.image(rgb)
    if enhanced:
        lab=cv2.cvtColor(padded[roi.content].copy(),cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(4,4)).apply(lab[:,:,0])
        padded[roi.content]=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    tensor=normalized(padded)[None].to(study.device)
    torch.cuda.synchronize(study.device)
    torch.cuda.reset_peak_memory_stats(study.device)
    initial=torch.cuda.memory_allocated(study.device)
    t=perf_counter()
    with torch.inference_mode():
        probs=study.model(tensor).sigmoid()
    torch.cuda.synchronize(study.device)
    ms=(perf_counter()-t)*1000
    peak=torch.cuda.max_memory_allocated(study.device)
    assert tuple(probs.shape)==(1,4,side,side)
    return roi,probs[0,:2].cpu().numpy(),ms,(peak-initial)/1048576


def remove_islands(mask):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<=2:
        return mask
    areas=stats[1:,4]
    main=int(areas.argmax())+1
    if int(areas.sum()-areas.max())<=.02*areas.max():
        return (labels==main).astype(np.uint8)
    return mask


def binary(roi,probs,threshold=.5,clean=False):
    outer=probs[0]>=.5
    raw=(probs[1]>=threshold)&outer
    if clean:
        raw=remove_islands(raw.astype(np.uint8))
    return roi.unletterbox(outer),roi.unletterbox(raw)


def shape_features(frame,roi,outer,hole,obj,peers,old_limits):
    # The old exterior envelope is preserved, with its child-area bound
    # evaluated separately as one of the inner-hole measurements.
    limits={k:v for k,v in old_limits.items() if k!='child_fraction'}
    m=metrics(outer,hole,local_box(obj,roi),5)
    structural=quality_gate(roi,outer,hole,obj,peers,limits,m)
    if structural:
        return structural,m
    a,_=largest_outline(outer)
    b,_=largest_outline(hole)
    ec=cv2.fitEllipse(a.astype(np.float32))
    hc=cv2.fitEllipse(b.astype(np.float32))
    center=np.asarray(hc[0])
    radius=np.mean(ec[1])/2
    m['center_offset_ratio']=float(np.linalg.norm(center-ec[0])/radius)
    crop=frame[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Sample the observed contour, comparing local contrast immediately
    # inside/outside rather than assigning all reflected metal to foreground.
    near=b[(np.arange(96)*len(b)//96).astype(int)]
    vectors=near-center
    vectors/=np.maximum(1,np.linalg.norm(vectors,axis=1,keepdims=True))
    gap=max(2.,min(hc[1])*.075)
    def sample(q):
        x,y=np.rint(q).astype(int).T
        return gray[np.clip(y,0,gray.shape[0]-1),np.clip(x,0,gray.shape[1]-1)]
    differences=np.abs(sample(near+gap*vectors)-sample(near-gap*vectors))
    m['boundary_contrast_median']=float(np.median(differences))
    return '',m


def check_features(m,old_band,new):
    if m['center_offset_ratio']>new['max_center_offset_ratio']:
        return 'HOLE_CENTER_UNSUPPORTED'
    lo,hi=new['area_guard']
    if not lo<=m['child_fraction']<=hi:
        return 'HOLE_AREA_IMPLAUSIBLE'
    # Independently measured photometric support is required to make an
    # exception to the usual observed area envelope.
    if not old_band[0]<=m['child_fraction']<=old_band[1] and m['boundary_contrast_median']<new['min_edge_contrast']:
        return 'HOLE_RATIO_AND_EDGE_UNSUPPORTED'
    return ''
