import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.stage3.evaluate_geometry_oracle import LocalForeground, bind
from src.improvements.unet_system_ablation import analyze_masks, preserve_id0, replace_measurement
from src.models.baseline3.size_repaired import foreground_conservation
from src.stage3.unet.dataset import Roi


class UnetSystemAblationTests(unittest.TestCase):
    def setUp(self):
        self.obj = dict(detection_id=0, class_id=5, xmin=27, ymin=31, xmax=74, ymax=79)
        self.roi = Roi(10, 15, 90, 90, 90, 90, 0, 0, 90)
        self.settings = dict(box_edge_allowance_px=2, minimum_box_ownership=.98)
        self.outer = np.zeros((90, 90), np.uint8)
        self.hole = np.zeros_like(self.outer)
        cv2.circle(self.outer, (40, 40), 22, 1, -1)
        cv2.circle(self.hole, (40, 40), 12, 1, -1)

    def test_washer_paired_mask_preserves_aperture_and_original_dimension_lines(self):
        evidence = analyze_masks(self.roi, self.outer, self.hole, self.obj, [1, 1], self.settings, {}, True)
        self.assertEqual(evidence.measurement['status'], 'MEASURED_CANDIDATE')
        self.assertEqual(evidence.metal[40, 40], 0)
        self.assertEqual(evidence.metal[40, 54], 1)
        old = dict(status='UNMEASURABLE', contours_xy=[])
        replacement = replace_measurement(old, evidence, self.obj)
        estimated = np.asarray(replacement['dimensions']['outer_diameter']['line_xy'])
        frozen_origin = [3, 7]  # max(24, round(.35 * 48))
        unet_line = np.asarray(evidence.measurement['dimensions']['outer_diameter']['line_xy'])
        np.testing.assert_allclose(estimated+frozen_origin, unet_line+[self.roi.left, self.roi.top])
        self.assertEqual(replacement['contours_xy'], [])

    def test_outside_box_masks_are_ineligible_for_both_channels(self):
        evidence = analyze_masks(self.roi, np.roll(self.outer, 26, axis=1), self.hole,
                                 self.obj, [1, 1], self.settings, {}, True)
        self.assertEqual(evidence.foreground_reason, 'OUTER_CONTOUR_OUTSIDE_DETECTION')
        self.assertEqual(evidence.size_reason, evidence.foreground_reason)
        self.assertIsNone(evidence.metal)
        self.assertIsNone(evidence.measurement)

    def test_local_mask_cannot_erase_unmatched_foreground_outside_support(self):
        shape = (40, 40)
        owned = np.zeros(shape, np.uint8)
        owned[4:8, 4:8] = 1
        proxy = LocalForeground(owned)
        foreground = bind(foreground_conservation, cv2=proxy)
        provider = SimpleNamespace(
            width=40, height=40, basis=np.zeros((*shape, 1)), gray=np.zeros(shape, np.uint8),
            config={'parameters': {'difference_threshold': 10, 'kernel_size': 1, 'minimum_area': 5}},
            process=lambda frame, raw: dict(illumination_coefficients=[0], counts_complete=True,
                                            background_usable=True))
        frame = np.zeros((*shape, 3), np.uint8)
        frame[27:32, 25:31] = 200
        raw = dict(objects=[dict(detection_id=0)])
        supports = {0: [[[4, 4], [7, 4], [7, 7], [4, 7]]]}
        result = foreground(provider, frame, raw, supports)
        self.assertEqual(proxy.added, 16)
        self.assertFalse(result['counts_complete'])
        self.assertEqual(result['residual_regions'][0]['area_pixels'], 30)

    def test_changed_support_cannot_remove_an_existing_id0(self):
        backend = SimpleNamespace(rejudge=lambda result, counts: result)
        candidate = dict(objects=[dict(detection_id=4, class_id=2)], inspection={'failure_reasons': []})
        baseline = {4: dict(detection_id=4, class_id=0)}
        result = preserve_id0(backend, candidate, baseline, {4}, {})
        self.assertEqual(result['objects'], [baseline[4]])
        self.assertEqual(result['inspection']['protected_frozen_id0'], [4])


if __name__ == '__main__':
    unittest.main()
