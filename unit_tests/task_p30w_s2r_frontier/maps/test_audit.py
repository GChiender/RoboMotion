import unittest
from s2r_frontier import map_verify as audit


class Clearance(unittest.TestCase):
    scene = dict(size=[9,8],boxes=[[3,3,5,4,2]])

    def test_internal_intersection_is_not_free(self):
        self.assertEqual(audit.segment_margin(self.scene,[1.5,3.1],[7.5,3.1]),0)

    def test_tangent(self):
        self.assertAlmostEqual(audit.segment_margin(self.scene,[2,2.2],[6,2.2]),.8)

    def test_wall_clearance(self):
        self.assertAlmostEqual(audit.segment_margin(self.scene,[.79,1],[2,2]),.79)

    def test_corner_projection(self):
        self.assertAlmostEqual(audit.segment_margin(self.scene,[2,3],[3,2]),.5**.5)

    def test_static_endpoint(self):
        self.assertAlmostEqual(audit.segment_margin(self.scene,[3,5],[3,5]),1)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            audit.segment_margin(self.scene,[float('nan'),2],[3,5])

    def test_scaled_rotated_translated(self):
        a=dict(size=[8,8],boxes=[[1,1,2,4,1],[2,3,4,4,2]])
        b=dict(size=[9,8],boxes=[[1,1,7,2,1],[1,2,3,4,1]])
        self.assertEqual(audit.normalized(a),audit.normalized(b))

    def test_split_versus_single(self):
        b=dict(size=[8,8],boxes=[[1,1,2,4,1],[2,1,3,4,2]])
        self.assertEqual(audit.normalized(self.scene),audit.normalized(b))

    def test_gap_not_merged(self):
        b=dict(size=[8,8],boxes=[[1,1,2,4,1],[2.1,1,3,4,2]])
        self.assertNotEqual(audit.normalized(self.scene),audit.normalized(b))

    def test_invalid_box(self):
        with self.assertRaises(ValueError):
            audit.normalized(dict(size=[8,8],boxes=[[1,1,2,9,1]]))

    def test_overlapping_boxes(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            audit.inspect_scene('X',dict(id='X',size=[8,8],boxes=[[1,1,2,4,1],[1.9,1,3,4,2]]))
