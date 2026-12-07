"""Residue conservation, attribution vetoes and immutable business decisions."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from development_gate import dev_path
from residual import REGIONS, Regions, distances, explain, residual_failures, spatial_labels, update_verdict
from run_replay import ForegroundCache

PROFILE=dict(band_px=2.,min_gradient=10.,polarity=-1,minimum_abs_diff=40,
             min_core_fraction=.5,component_min_area=30)


def data():
    yy,xx=np.mgrid[:80,:80]
    owner=(xx>=10)&(xx<51)&(yy>=10)&(yy<60)
    peers=(xx>=52)&(xx<61)&(yy>=30)&(yy<=52)
    outer=(xx-31)**2+(yy-35)**2<=16**2
    hole=(xx-31)**2+(yy-35)**2<=6**2
    metal=owner&outer&~hole&~peers
    r=Regions(owner,peers,outer,hole,metal,distances(outer)+distances(~outer),distances(hole),distances(peers))
    raw=metal | hole | peers
    raw[65:73,64:72]=True
    photo=tuple(np.full(raw.shape,v,np.float32) for v in (150.,-60.,120.,10.))
    return raw,r,photo


def labels(m):
    return cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)


@pytest.mark.parametrize('mode',['R0','R1','R2','R3','R4'])
def test_partition_is_exact_and_hole_peer_outside_unknown_are_protected(mode):
    raw,regions,p=data()
    before=raw.copy()
    x,y,rules=explain(mode,raw,labels(raw),regions,p,PROFILE)
    assert np.array_equal(raw,before) and np.array_equal(x|y,raw)
    assert not (x&y).any() and np.array_equal(x,rules!=0)
    assert not (x & (regions.hole|regions.peer|~regions.owner)).any()
    assert y[65:73,64:72].all()
    a,b,_=explain(mode,raw,labels(raw),regions,p,PROFILE)
    assert np.array_equal(a,x) and np.array_equal(b,y)


def test_region_partition_gives_precedence_to_aperture_and_peer_boxes():
    _,r,_=data()
    coded=spatial_labels(r,2)
    assert all(REGIONS[i] for i in np.unique(coded))
    assert (coded[r.hole]==2).all() and (coded[r.peer]==5).all()


def test_large_independent_component_next_to_edge_is_never_wholly_explained():
    raw,r,p=data()
    raw[:]=False
    raw[20:25,45:51]=True
    for mode in ('R2','R3','R4'):
        x,y,_=explain(mode,raw,labels(raw),r,p,PROFILE)
        assert y.any() and not (x & (r.peer|r.hole)).any()


def test_original_residual_stays_blocking_when_fragmented_below_size():
    before=np.zeros((80,80),bool)
    before[20:24,10:40]=True
    after=before.copy()
    after[:,16:35]=False
    assert residual_failures(after,labels(before),30)==([],[1])


def model(status,id0=0):
    return dict(status=status,non_catalogue_count=id0,difference={'5':0},expected_counts={'5':1},
                inspection=dict(calibration_compatible=True,
                    foreground=dict(background_usable=True,reason='UNMATCHED_FOREGROUND; object 2: NO_FOREGROUND_SUPPORT'),
                    review_reasons=['UNMATCHED_FOREGROUND; object 2: NO_FOREGROUND_SUPPORT','other measurement']))


@pytest.mark.parametrize('status,id0',[('FAIL',1),('FAIL',0),('REVIEW',1),('PASS',0)])
def test_locked_decisions_remain_unchanged(status,id0):
    result=model(status,id0)
    raw,_,_=data()
    assert update_verdict(None,result,raw,labels(raw),30) is result


def test_removing_residual_keeps_other_foreground_and_dimension_checks():
    r=model('REVIEW')
    raw,_,_=data()
    x=update_verdict(SimpleNamespace(rejudge=lambda out,counts:out),r,np.zeros_like(raw),labels(raw),30)
    assert x['inspection']['review_reasons']==['other measurement','object 2: NO_FOREGROUND_SUPPORT']
    assert not x['inspection']['foreground']['counts_complete']


def test_foreground_cache_requires_same_observations_and_original_frame():
    f=np.zeros((4,4),np.uint8)
    raw={}
    provider=SimpleNamespace(process=lambda frame,observation: {'identical':True})
    cache=ForegroundCache(provider,f,raw,None)
    item=cache.process(f,raw)
    assert cache.process(f,raw) is item
    with pytest.raises(AssertionError):
        cache.process(f.copy(),raw)


def test_calibration_excludes_public_validation_images():
    with pytest.raises(AssertionError):
        dev_path({'original_image_path':'datasets/mechanical_components_v2/public/validation/images/A067.jpg'})
