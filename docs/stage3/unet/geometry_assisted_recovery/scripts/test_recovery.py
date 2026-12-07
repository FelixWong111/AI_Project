"""Guard regressions for the independent geometry recovery experiment."""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from scripts.stage3.evaluate_geometry_oracle import bind
from src.models.baseline3.size_repaired import foreground_conservation
from src.stage3.unet.dataset import Roi
from compare_abc import run_variant
from recovery import Evidence, SupportCapture, disagreement, native_measurement, targets


def box(cid=5,index=0,x=(12,64),y=(12,64)):
    return dict(class_id=cid,detection_id=index,xmin=x[0],ymin=y[0],xmax=x[1],ymax=y[1],score=.9)


def verdict(status='REVIEW',id0=0,diff=0):
    return dict(status=status,non_catalogue_count=id0,difference={'5':diff},objects=[box()],
                inspection=dict(calibration_compatible=True,foreground={'background_usable':True}))


def test_selects_missing_geometry_on_b_and_compares_both_on_c():
    raw={'objects':[box()]}
    usable={0:dict(status='MEASURED_CANDIDATE',contours_xy=[[[1,2],[1,3],[2,3]]])}
    failed={0:dict(status='UNMEASURABLE',contours_xy=[])}
    assert not targets(raw,verdict(),usable,'B')
    assert targets(raw,verdict(),usable,'C')==raw['objects']
    assert targets(raw,verdict(),failed,'B')==raw['objects']


@pytest.mark.parametrize('ref',[verdict('FAIL'),verdict('PASS'),verdict(id0=1),verdict(diff=1)])
def test_hard_fail_original_pass_and_id0_never_ask_for_unet(ref):
    assert not targets({'objects':[box()]},ref,{},'C')


def test_model_error_returns_unmodified_frozen_result():
    def invalid(*_):
        raise RuntimeError('test inference failure')
    ref=verdict()
    study=SimpleNamespace(predict_masks=invalid)
    out,_,trace,_,_=run_variant(study,None,{'objects':[box()]},{},ref,{},None,'B',{})
    assert out is ref and trace[0]['selection']=='UNET_INFERENCE_ERROR'


def ring():
    theta=np.linspace(0,2*np.pi,96,endpoint=False)
    circle=np.column_stack((np.cos(theta),np.sin(theta)))
    return Evidence('',outer=38+20*circle,child=38+8*circle)


def test_washer_aperture_and_peer_excluded_in_support_and_dilation():
    e=ring()
    peer=box(3,1,x=(53,75),y=(18,40))
    capture=SupportCapture({'objects':[box(),peer]},(80,80),{0:e})
    plane=np.zeros((80,80),np.uint8)
    capture.fillPoly(plane,[np.rint(e.outer).astype(np.int32)],1)
    expanded=capture.dilate(plane,np.ones((7,7),np.uint8))
    assert plane[39,30]==0 and expanded[39,30]==0
    assert plane[38,22] and expanded[38,22]
    assert not expanded[18:40,53:75].any()
    assert not expanded[:12].any()


@pytest.mark.parametrize('extra',[None,'hole','outside'])
def test_real_frozen_foreground_operator_retains_unexplained_extra(extra):
    e=ring()
    w=h=80
    raw={'objects':[box()]}
    provider=SimpleNamespace(
        width=w,height=h,gray=np.full((h,w),200,np.float32),basis=np.zeros((h,w,6),np.float32),
        process=lambda *a:{'counts_complete':True,'background_usable':True,'illumination_coefficients':[0]*6},
        config={'parameters':{'minimum_area':30,'difference_threshold':40,'kernel_size':3}})
    frame=np.full((h,w,3),200,np.uint8)
    cv2.circle(frame,(38,38),20,(50,50,50),-1)
    cv2.circle(frame,(38,38),8,(200,200,200),-1)
    if extra=='hole':
        frame[35:42,35:42]=50
    elif extra=='outside':
        frame[54:64,67:77]=50
    capture=SupportCapture(raw,(h,w),{0:e})
    result=bind(foreground_conservation,cv2=capture)(provider,frame,raw,{0:[e.outer]})
    assert result['counts_complete']==(extra is None)
    if extra:
        assert result['residual_regions']


def test_pixel_inverse_and_native_crop_offset_leave_mm_unchanged():
    roi=Roi.from_box([90,80,180,170],(320,240),192,.18)
    points=np.array([[100.5,99.5],[178.25,158.75]])
    assert np.allclose(roi.inverse(roi.project(points)),points)
    obj=box(x=(90,180),y=(80,170))
    pad=round(90*.35)
    native0=np.array([90-pad,80-pad])
    mm=2.5
    e=Evidence('',business={'dimensions':{'outer_diameter':{'line_xy':(points-[roi.left,roi.top]).tolist(),
        'mm_estimate':mm,'pixels':float(np.linalg.norm(points[1]-points[0]))}},'diagnostics':{}},outer=points)
    result=native_measurement(e,obj,roi)
    got=result['dimensions']['outer_diameter']
    assert np.allclose(got['line_xy'],points-native0)
    assert got['mm_estimate']==mm


def test_dual_evidence_conflict_uses_like_for_like_mm_and_uncertainty():
    def m(a,b):
        return dict(dimensions={'outer_diameter':{'mm_estimate':a},'inner_diameter':{'mm_estimate':b}},
                    diagnostics={'measurement_uncertainty_mm':.05})
    a={'outer_diameter':.2,'inner_diameter':.1}
    assert not disagreement(m(15,5),m(15.15,5.1),5,a)
    assert disagreement(m(15,5),m(15.15,5.3),5,a)==['inner_diameter']
