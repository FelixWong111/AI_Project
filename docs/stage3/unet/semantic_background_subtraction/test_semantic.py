"""Software checks for aperture geometry, local photometry and native rejudging."""
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import protection_trials
from semantic import compensation, exclusion, interior, local_photometry
from src.models.baseline3.size_repaired import RepairedSizeBackend


def test_erosion_preserves_only_the_aperture_core():
    hole = np.zeros((70, 70), bool)
    hole[25:45, 25:45] = True
    once, twice = interior(hole, 1), interior(hole, 2)
    assert not (twice & ~once).any() and not (once & ~hole).any()
    assert int(twice.sum()) == 16 * 16


def test_local_fit_cannot_learn_from_the_owner_neighbor_or_foreground():
    h = w = 80
    ref = np.repeat(np.arange(90, 170, dtype=np.uint8)[None, :], h, axis=0)
    ref = ref.astype(np.float32)
    observed = (ref + 4).astype(np.uint8)
    owner, neighbors, foreground = [np.zeros((h, w), bool) for _ in range(3)]
    owner[30:50, 30:50] = True
    neighbors[10:42, 13:28] = True
    foreground[10:25, 30:65] = True
    observed[owner | neighbors | foreground] = 255
    frame = np.repeat(observed[:, :, None], 3, axis=2)
    provider = SimpleNamespace(width=w, height=h, gray=ref, basis=np.zeros((h, w, 1)))
    fg = dict(illumination_coefficients=[0.])
    photo = local_photometry(provider, frame, fg, foreground, owner, neighbors, 40)
    assert photo is not None and photo[3] == 4.
    assert np.all(compensation(photo, 'offset')[~(owner | neighbors | foreground)[photo[0]]] == 0.)
    assert not exclusion('P3', owner, 2, photo, 'offset', 40).any()
    assert local_photometry(provider, frame, fg, np.ones_like(foreground), owner, neighbors, 40) is None


@pytest.fixture
def native():
    obj = object.__new__(RepairedSizeBackend)
    obj.detector = SimpleNamespace(_params={'max_det': 100})
    obj.foreground = SimpleNamespace(config={'parameters': {'minimum_area': 30, 'difference_threshold': 40}})
    return obj


@pytest.mark.parametrize('mode', ['P1', 'P2', 'P3'])
def test_business_protection_and_documented_masking_risk(native, mode):
    cases = {r['case']: r for r in protection_trials(native, dict(radius=2, strategy='gain')) if r['mode'] == mode}
    for name in ('SHIFTED_HOLE', 'OVERSIZED_HOLE', 'PEER_IN_APERTURE', 'MISSED_OBJECT_OUTSIDE_HOLE'):
        assert cases[name]['after'] == 'REVIEW' and cases[name]['pixels_removed'] == 0
    for name in ('DETECTED_ID0', 'DETECTED_EXTRA'):
        assert cases[name]['after'] == 'FAIL' and cases[name]['pixels_removed'] == 0
    for name in ('INDEPENDENT_OUTSIDE_RESIDUAL', 'INDEPENDENT_FOREGROUND_SUPPORT'):
        assert cases[name]['after'] == 'REVIEW' and cases[name]['pixels_removed'] > 0
    assert cases['NORMAL_HOLE_LIGHT_SHIFT']['after'] == 'PASS'
    assert cases['MISSED_OBJECT_NEAR_THRESHOLD_IN_HOLE']['after'] == 'PASS'
    assert cases['MISSED_OBJECT_STRONG_IN_HOLE']['after'] == ('REVIEW' if mode == 'P3' else 'PASS')
