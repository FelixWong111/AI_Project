import unittest

import cv2
import numpy as np

from scripts.stage3.evaluate_geometry_oracle import LocalForeground
from scripts.stage3.oracle_contours import associate, create_masks, measure


class OracleContourTests(unittest.TestCase):
    def test_annulus_preserves_hole_and_reports_diameters(self):
        angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        radial = np.column_stack((np.cos(angle), np.sin(angle)))
        center = np.array([200, 200])
        outer, inner = center + 70 * radial, center + 26 * radial
        result, (origin, material, aperture) = measure(outer, inner, [10, 10], True, {})
        self.assertEqual(result['status'], 'MEASURED_CANDIDATE')
        self.assertAlmostEqual(result['dimensions']['outer_diameter']['mm_estimate'], 14)
        self.assertAlmostEqual(result['dimensions']['inner_diameter']['mm_estimate'], 5.2, places=5)
        x, y = center - origin
        self.assertEqual((material[y, x], aperture[y, x], material[y, x + 40]), (0, 1, 1))

    def test_shaft_width_and_underhead_length_exclude_wider_head(self):
        outer = np.array([[40, 70], [80, 70], [80, 80], [290, 80], [300, 100],
                          [290, 120], [80, 120], [80, 130], [40, 130]])
        shaft = np.array([[80, 80], [290, 80], [300, 100], [290, 120], [80, 120]])
        result, _ = measure(outer, shaft, [10, 10], False, {})
        self.assertEqual(result['status'], 'MEASURED_CANDIDATE')
        self.assertAlmostEqual(result['dimensions']['underhead_length']['mm_estimate'], 22)
        self.assertAlmostEqual(result['dimensions']['thread_major_diameter']['mm_estimate'], 4)

    def test_open_edges_are_retained_and_ambiguous_ownership_is_rejected(self):
        task = {'target_id': 'W1', 'labelme_rectangle_number': '1'}
        rectangle = {'points': [[0, 0], [10, 10]]}
        shape = {'label': 'Washer-Inner', 'points': [[2, 4], [5, 2], [7, 3]], 'shape_type': 'linestrip'}
        target, label, kind, points = associate(shape, [task], [rectangle], [11, 11])
        self.assertEqual((target, label, kind), ('W1', 'washer_inner', 'linestrip'))
        np.testing.assert_array_equal(points, shape['points'])
        with self.assertRaisesRegex(ValueError, 'Ambiguous contour ownership'):
            associate(shape, [task, {**task, 'target_id': 'W2'}], [rectangle], [11, 11])

    def test_invalid_nesting_is_rejected(self):
        outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
        with self.assertRaisesRegex(ValueError, 'extends beyond'):
            create_masks(outer, outer + 3, True)

    def test_foreground_adds_only_local_evidence_after_frozen_morphology(self):
        original = np.zeros((7, 7), np.uint8)
        original[1, 1] = 1
        local = np.zeros_like(original)
        local[4, 4] = 1
        kernel = np.ones((1, 1), np.uint8)
        proxy = LocalForeground(local)
        opened = proxy.morphologyEx(original, cv2.MORPH_OPEN, kernel)
        np.testing.assert_array_equal(opened, original)
        closed = proxy.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        np.testing.assert_array_equal(closed, original | local)
        self.assertEqual(proxy.added, 1)
