"""Tests for defense-independent matching and lossless residual export."""
import numpy as np

from compare import rle
from score import assignment


def test_localization_is_unique_and_class_agnostic():
    target = dict(xmin=0,ymin=0,xmax=10,ymax=10,class_id='0')
    second = dict(xmin=20,ymin=20,xmax=30,ymax=30,class_id='1')
    off_target = dict(xmin=40,ymin=40,xmax=50,ymax=50,class_id=0)
    matching_second = second | {'class_id': 0}
    matching_target = target | {'class_id': 5}
    got = assignment([off_target,matching_second,matching_target],[target,second])
    assert got == {0:(matching_target,1.),1:(matching_second,1.)}
    assert len(assignment([matching_target],[target,target])) == 1
    assert assignment([off_target],[target]) == {}


def test_residual_encoding_preserves_all_pixels_and_missing_state():
    src = np.array([[1,0,0,1],[1,1,0,0],[0,0,1,1]],np.uint8)
    encoded = rle(src)
    dest = np.zeros(src.size,np.uint8)
    for first,n in zip(*encoded['runs'],strict=True):
        dest[first:first+n] = 1
    assert np.array_equal(dest.reshape(encoded['shape']),src)
    assert rle(None) is None
    assert rle(np.zeros((1,1),bool))['runs'] == [[],[]]
