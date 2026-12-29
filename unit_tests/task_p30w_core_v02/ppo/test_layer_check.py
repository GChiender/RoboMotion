import torch
import unittest
from layer_check import geometry, split


class LayerTests(unittest.TestCase):
    def test_K1_only_head_or_trunk(self):
        z = torch.zeros((3, 2), dtype=torch.float64)
        h = z.clone()
        h[:, 0] = 0.2
        for values, expected in [
            ((z, z, z, z), (0, 0, 0, 0)),
            ((z, h, z, h), (0.5, 0, 0, 0.5)),
            ((z, z, h, h), (0, 0.5, 0, 0.5)),
            ((z, h, -h, z), (0.5, 0.5, -1, 0)),
        ]:
            result = split(*values)
            self.assertEqual(tuple(result), ("trunk", "head", "cross", "total"))
            for a, b in zip(result.values(), expected, strict=True):
                self.assertAlmostEqual(a, b)

    def test_K1_finite_interaction(self):
        z = torch.zeros((3, 2), dtype=torch.float64)
        x = z.clone()
        x[:, 0] = 0.4
        result = split(z, z, z, x)
        self.assertEqual(tuple(result.values()), (0.5, 0.5, 1.0, 2.0))

    def test_K2_zero_orthogonal_opposed(self):
        x = torch.tensor([3.0, 4.0])
        for y, expected in [
            (torch.zeros(2), None),
            (torch.tensor([4.0, -3.0]), 0.0),
            (-x, -1.0),
        ]:
            self.assertEqual(
                geometry(x, y),
                dict(actor_norm=5.0, critic_norm=float(y.norm()), cosine=expected),
            )

    def test_K3_two_archives(self):
        from layer_check import report

        data = report()
        for key, expected in [
            ("G01", 0.03118213266134262),
            ("G02", 0.03300962597131729),
        ]:
            self.assertEqual(len(data[key]), 3)
            self.assertEqual(data[key][2]["rejected"]["sample_kl"], expected)
        self.assertEqual((data["new_samples"], data["updates"]), (0, 0))

    def test_K4_proposed_adaptive_boundaries(self):
        from kl_rule import proposed_rate

        f = proposed_rate
        self.assertAlmostEqual(f(0.0003, 0.020001, 0.02), 0.0002)
        self.assertAlmostEqual(f(0.0001, 0.004999, 0.01), 0.00015)
        for k in (0.0, 0.005, 0.02):
            self.assertEqual(f(0.0001, k, 0.03), 0.0001)
        self.assertEqual(f(0.0003, 0.00001, 0), 0.0003)
        self.assertEqual(f(0.00001, 0.025, 0), 0.00001)
        for k, s in (
            (0.021, 0.030001),
            (float("nan"), 0.01),
            (0.02, float("inf")),
            (-1.0, 0.01),
        ):
            with self.assertRaises(FloatingPointError):
                f(0.0003, k, s)
