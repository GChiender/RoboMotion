from pathlib import Path
import math
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Tools/p30_route_sim'))
from slip_score import rectangle_clearance

class DistanceCrossCheck(unittest.TestCase):
    def test_500_rotated_boxes_match_independent_polygon_intersection_and_edge_distance(self):
        rng=np.random.default_rng(7131)
        wall=((1.2,0.),(1.34,1.2),0.)
        vertices=cv2.boxPoints(wall)
        samples=np.column_stack((rng.uniform(-1,4,500),rng.uniform(-2,2,500),rng.uniform(-math.pi,math.pi,500)))
        distances=rectangle_clearance(samples,.486,.30229,(.53,-.6,1.87,.6))
        for (x,y,yaw),gap in zip(samples,distances):
            rect=((float(x),float(y)),(.972,.60458),math.degrees(yaw))
            code,_=cv2.rotatedRectangleIntersection(rect,wall)
            if code!=cv2.INTERSECT_NONE:
                self.assertLessEqual(gap,2e-6)
            else:
                corners=cv2.boxPoints(rect)
                edge_min=min([abs(cv2.pointPolygonTest(vertices,tuple(map(float,point)),True)) for point in corners]
                            +[abs(cv2.pointPolygonTest(corners,tuple(map(float,point)),True)) for point in vertices])
                self.assertAlmostEqual(gap,edge_min,delta=2e-6)
