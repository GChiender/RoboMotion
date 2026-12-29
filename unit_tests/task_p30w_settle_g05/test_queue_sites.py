from queue_sites import TRIALS, one, jobs, check_grid, compare, model
from queue_witness import CASES
from review import BASE, rows
from joint_guard import data
from guard_review import ident, detail
import unittest


class SceneCoverage(unittest.TestCase):
    def test_layout_motion_matrix(self):
        z = jobs("bound")
        self.assertEqual(len(set(z)), 34 * 8)
        with self.assertRaises(ValueError):
            jobs("deploy")
        with self.assertRaises(ValueError):
            check_grid([], "bound")

    def test_fixed_physics_and_contact_detection(self):
        z = one(("bound", "K203", "opposite"))
        ref = detail(data(BASE / "bound_focus"))[("all_4ms", CASES["opposite"])]
        r = {k: str(v) for k, v in z.items()}
        compare(r, ref)
        self.assertFalse(r["hit"])
        self.assertGreater(float(r["clearance_m"]), 0.0)
        with self.assertRaises(ValueError):
            compare(dict(r, mit_hash="0" * 64), ref)
        with self.assertRaises(ValueError):
            compare(dict(r, geometry_pass="1", hit="wall"), ref)
        with self.assertRaises(ValueError):
            compare(dict(r, geometry_pass="1", clearance_m="0"), ref)
