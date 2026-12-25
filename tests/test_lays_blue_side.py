"""Regression checks for side panels leaking into sealed ends or broad faces."""
import unittest

import cv2
import numpy as np

from video_obb_pipeline.lays_blue_side import complete_visible_side, valid_side_quad


class FiniteBlueSideTests(unittest.TestCase):
    def test_bag_seal_and_broad_front_cannot_enlarge_side(self):
        frame=np.zeros((640,320,3),np.uint8)
        mask=np.zeros(frame.shape[:2],np.uint8)
        cv2.fillPoly(mask,[np.int32([[70,12],[180,30],[280,180],
                                    [270,580],[80,620],[40,190]])],1)
        folds=np.float32([[75,145],[150,150],[164,545],[85,553]])
        result,details=complete_visible_side(frame,mask.astype(bool),folds,{})
        np.testing.assert_allclose(result,folds)
        self.assertFalse(details['top_or_bottom_extrapolated'])

    def test_visibility_can_only_trim_the_finite_side(self):
        frame=np.zeros((640,320,3),np.uint8)
        mask=np.zeros(frame.shape[:2],np.uint8)
        mask[125:550,80:280]=1
        folds=np.float32([[72,105],[163,112],[174,570],[72,575]])
        result,details=complete_visible_side(frame,mask.astype(bool),folds,{})
        self.assertEqual(details['status'],'finite_texture_side_folds')
        self.assertTrue(valid_side_quad(result,frame.shape))
        for pt in result:
            x,y=np.rint(pt).astype(int)
            self.assertTrue(mask[y,x])
            self.assertGreaterEqual(cv2.pointPolygonTest(folds,tuple(map(float,pt)),True),-1.)

    def test_edge_on_panel_is_trimmed_instead_of_widened(self):
        frame=np.zeros((640,220,3),np.uint8)
        mask=np.zeros(frame.shape[:2],np.uint8)
        cv2.fillPoly(mask,[np.int32([[65,55],[175,55],[175,600],
                                    [111,600],[99,520],[75,180]])],1)
        folds=np.float32([[80,65],[108,70],[110,550],[78,560]])
        result,details=complete_visible_side(frame,mask.astype(bool),folds,{})
        self.assertEqual(details['status'],'finite_texture_side_folds')
        self.assertTrue(valid_side_quad(result,frame.shape))
        for pt in result:
            x,y=np.rint(pt).astype(int)
            self.assertTrue(mask[y,x])
            self.assertGreaterEqual(cv2.pointPolygonTest(folds,tuple(map(float,pt)),True),-1.)


if __name__=='__main__':
    unittest.main()
