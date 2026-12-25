"""Known projective geometry and repeated-instance regression checks (CPU)."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from video_obb_pipeline.oreo_side import CANON, SideMatcher, polygon_mask, valid_quad

ROOT = Path(__file__).resolve().parents[1]


class OreoSideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.matcher = SideMatcher(ROOT/'assets/oreo1/references.json')

    def test_two_identical_products_keep_distinct_perspective_planes(self):
        image = np.full((720, 1280, 3), 155, np.uint8)
        expected = [np.float32([[130, 105], [302, 131], [335, 615], [172, 601]]),
                    np.float32([[720, 278], [903, 231], [1035, 613], [867, 646]])]
        patch = self.matcher.refs[0]['canonical']
        for q in expected:
            H = cv2.getPerspectiveTransform(CANON, q)
            warped = cv2.warpPerspective(patch, H, (1280, 720))
            region = polygon_mask(image.shape, q)
            image[region] = warped[region]
        # A separate blue patch is a distractor, not a third instance.
        cv2.rectangle(image, (470, 120), (580, 630), (160, 45, 5), -1)
        found = self.matcher.detect(image)
        self.assertEqual(len(found), 2)
        for actual, truth in zip(found, expected):
            error = np.linalg.norm(np.asarray(actual['quad'])-truth, axis=1)
            self.assertLess(float(error.max()), 6.)

    def test_cross_instance_and_rotated_false_planes_rejected(self):
        self.assertFalse(valid_quad(np.float32([[200, 100], [500, 130], [350, 500], [700, 480]]), (720, 1280)))
        self.assertFalse(valid_quad(np.float32([[200, 100], [200, 500], [500, 500], [500, 100]]), (720, 1280)))
        blank = np.full((720, 1280, 3), 100, np.uint8)
        self.assertEqual(self.matcher.detect(blank), [])


if __name__ == '__main__':
    unittest.main()
