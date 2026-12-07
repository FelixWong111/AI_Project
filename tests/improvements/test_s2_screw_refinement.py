"""Geometry checks for the isolated S2 research pipeline."""

import unittest

import cv2
import numpy as np

from scripts.stage3.unet.s2_screw_refinement.refinement import edge_peaks, refine
from scripts.stage3.unet.s2_screw_refinement.pipeline import ScrewStudy
from scripts.stage3.unet.s2_screw_refinement.study import SETTINGS
from src.stage3.unet.annotations import read_json
from src.stage3.unet.dataset import Roi


class S2ScrewRefinementTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((160,470), 220, np.uint8)
        cv2.rectangle(self.gray, (73,40), (109,120), 45, -1)
        cv2.rectangle(self.gray, (110,65), (379,95), 55, -1)
        # An internal stripe cannot supply the two exterior edges.
        cv2.line(self.gray, (117,79), (372,79), 205, 2)
        self.outer = np.array([[70,38],[111,38],[111,61],[385,61],[385,99],
                               [111,99],[111,122],[70,122]], float)
        self.shaft = np.array([[101,61],[382,61],[382,99],[101,99]], float)
        self.direct = dict(dimensions=dict(
            underhead_length=dict(line_xy=[[101.,80.],[382.,80.]], pixels=281.),
            thread_major_diameter=dict(pixels=38.)))
        self.roi = Roi.from_box([0,0,470,160], (470,160), 192, 0.)
        self.scale = [10.,10.]
        self.settings = read_json(SETTINGS)

    def test_search_recovers_both_axial_edges_and_exterior_width(self):
        result, trace = refine(self.gray, self.roi, self.outer, self.shaft, self.direct, self.scale, self.settings)
        self.assertEqual(result['status'], 'MEASURED_CANDIDATE', result['reason'])
        dims = result['dimensions']
        length = dims['underhead_length']
        self.assertAlmostEqual(length['line_xy'][0][0], 109.5, delta=1.5)
        self.assertAlmostEqual(length['line_xy'][1][0], 379.5, delta=1.5)
        self.assertAlmostEqual(dims['thread_major_diameter']['pixels'], 31., delta=1.5)
        self.assertEqual(len(trace['cross_sections']), self.settings['body_sections'])

    def test_mask_without_image_edges_is_unmeasurable(self):
        result, _ = refine(np.full_like(self.gray, 220), self.roi, self.outer,
                           self.shaft, self.direct, self.scale, self.settings)
        self.assertEqual(result['status'], 'UNMEASURABLE')
        self.assertFalse(result['dimensions'])
        self.assertFalse(result['diagnostics']['quality_valid_for_rejection'])

    def test_conflicting_frozen_measurement_is_unmeasurable(self):
        prior = dict(dimensions=dict(underhead_length={'pixels': 200.}))
        result, trace = refine(self.gray, self.roi, self.outer, self.shaft, self.direct,
                              self.scale, self.settings, prior)
        self.assertEqual(result['reason'], 'FROZEN_AND_REFINED_GEOMETRY_CONFLICT')
        self.assertFalse(result['dimensions'])
        self.assertIn('underhead_length', trace['frozen_method_comparison'])

    def test_tip_without_enough_window_context_is_unmeasurable(self):
        late_tip = dict(dimensions=self.direct['dimensions'] | {
            'underhead_length': dict(line_xy=[[101.,80.],[386.,80.]], pixels=285.)})
        result, _ = refine(self.gray, self.roi, self.outer, self.shaft, late_tip,
                           self.scale, self.settings)
        self.assertEqual(result['reason'], 'TIP_IMAGE_EDGE_UNSUPPORTED')

    def test_signed_photometric_steps_do_not_wrap_at_uint8(self):
        p = np.tile(np.r_[np.full(18, 225), np.full(18, 30)], (2,1)).astype(np.uint8)
        smooth, _, present = edge_peaks(p, -1, 2.)
        self.assertLess(smooth[0,22]-smooth[0,13], 0.)
        self.assertTrue(present.any())

    def test_disabled_hook_leaves_reference_untouched(self):
        ref = {'status': 'PASS'}
        result, trace = ScrewStudy.variant_s2(None, None, None, None, ref, {}, None, {'enabled': False})
        self.assertIs(result, ref)
        self.assertFalse(trace['events'])


if __name__ == '__main__':
    unittest.main()
