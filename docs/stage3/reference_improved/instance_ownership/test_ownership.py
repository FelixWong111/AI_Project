"""Software-only fixtures. No benchmark image is opened."""
from types import SimpleNamespace

import numpy as np

from ownership import Window, assign, changed_boundary_evidence


def fixture():
    h,w=50,100
    r=SimpleNamespace(left=0,top=0,width=w,height=h)
    a=np.zeros((h,w),np.uint8)
    b=np.zeros_like(a)
    a[10:40,10:64]=1
    b[10:40,38:92]=1
    inner=np.zeros_like(a)
    frame=np.repeat(np.where(np.arange(w)<51,100,135)[None,:,None],3,axis=2).repeat(h,axis=0).astype(np.uint8)
    left=dict(class_id=1,xmin=8.,ymin=9.,xmax=68.,ymax=41.)
    right=dict(class_id=2,xmin=35.,ymin=9.,xmax=95.,ymax=41.)
    pa=a.astype(np.float32)*.95
    pb=b.astype(np.float32)*.95
    pa[:,51:]*=.65
    pb[:,:51]*=.65
    return frame,Window(0,0,w,h),{0:left,1:right},{0:(r,a,inner),1:(r,b,inner)},{0:pa,1:pb}


def test_watershed_and_ownership_conserve_exclusive_pixels():
    frame,w,objects,mask,prob=fixture()
    candidates, ambiguity=assign(frame,w,objects,mask,prob)
    a,b=(mask[i][1].astype(bool) for i in (0,1))
    contested=a&b
    for mode in ('O2','O3','O4'):
        ao,bo=(candidates[mode][i][1].astype(bool) for i in (0,1))
        assert (ao[a&~b]).all() and (bo[b&~a]).all()
        assert not (ao&bo).any()
        assert not (ao&~a).any() and not (bo&~b).any()
        assert np.array_equal(ambiguity[mode],contested&~ao&~bo)
    assert ambiguity['O4'].sum()>=ambiguity['O2'].sum()
    assert ambiguity['O4'].sum()>=ambiguity['O3'].sum()
    assert (candidates['O2'][0][1]&contested).any()
    assert (candidates['O3'][1][1]&contested).any()


def test_no_seed_keeps_contested_unassigned():
    frame,w,objects,mask,prob=fixture()
    prob[1][:]=.65
    candidates,ambiguity=assign(frame,w,objects,mask,prob)
    a,b=(mask[i][1].astype(bool) for i in (0,1))
    for mode in ('O2','O3','O4'):
        assert np.array_equal(ambiguity[mode],a&b)
        assert not (candidates[mode][0][1] & (a&b)).any()


def test_geometry_never_uses_truncated_child_or_boundary_without_edges():
    frame,_,_,mask,_=fixture()
    r,o,c=mask[0]
    trimmed=o.copy()
    trimmed[:,10:13]=0
    assert changed_boundary_evidence(np.zeros_like(frame),(r,o,c),(r,trimmed,c),np.zeros_like(o))=='CUT_WITHOUT_OBSERVED_EDGE'
    child=c.copy()
    child[20:24,10:12]=1
    assert changed_boundary_evidence(frame,(r,o,child),(r,trimmed,child&trimmed),np.zeros_like(o))=='CHILD_EVIDENCE_LOST'


def test_box_constraint_keeps_overlap_when_both_boxes_claim_same_pixels():
    frame,w,objects,mask,prob=fixture()
    methods,amb=assign(frame,w,objects,mask,prob)
    assert amb['O1'].any()
    assert (methods['O1'][0][1]&methods['O1'][1][1]).any()
    assert not (methods['O1'][0][1]&~w.box(objects[0])).any()
