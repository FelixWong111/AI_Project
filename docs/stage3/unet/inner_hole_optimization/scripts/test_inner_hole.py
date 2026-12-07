import cv2
import numpy as np

from inner_hole import binary, check_features, remove_islands
from src.stage3.unet.dataset import Roi


def test_outer_is_invariant_under_hole_threshold_and_hole_stays_inside():
    roi=Roi.from_box([7,7,53,53],(60,60),192,.18)
    p=np.zeros((2,192,192),np.float32)
    cv2.circle(p[0],(96,96),50,.99,-1)
    cv2.circle(p[1],(96,96),18,.51,-1)
    p[1,40,40]=.99
    a,b=binary(roi,p,.50)
    c,d=binary(roi,p,.55)
    assert np.array_equal(a,c)
    assert b.any() and not d.any()
    assert not np.any(b & (1-a))


def test_cleanup_only_removes_small_islands_and_never_invents_holes():
    sample=np.zeros((60,60),np.uint8)
    cv2.circle(sample,(30,30),10,1,-1)
    sample[1,1]=1
    clean=remove_islands(sample)
    assert not clean[1,1] and clean.sum()==sample.sum()-1
    cv2.circle(sample,(8,30),6,1,-1)
    assert np.array_equal(remove_islands(sample),sample)
    assert not remove_islands(np.zeros_like(sample)).any()


def test_out_of_band_hole_needs_edges_and_center_evidence():
    new=dict(max_center_offset_ratio=.09,area_guard=[.10,.16],min_edge_contrast=25.)
    original=(.120,.135)
    row=dict(center_offset_ratio=.03,child_fraction=.14,boundary_contrast_median=15.)
    assert check_features(row,original,new)=='HOLE_RATIO_AND_EDGE_UNSUPPORTED'
    assert check_features(row|{'boundary_contrast_median':40.},original,new)==''
    assert check_features(row|{'center_offset_ratio':.2},original,new)=='HOLE_CENTER_UNSUPPORTED'
    assert check_features(row|{'child_fraction':.3},original,new)=='HOLE_AREA_IMPLAUSIBLE'
