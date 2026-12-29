from copy import deepcopy
import unittest
from momentum_review import summarize, paired
from mid_momentum import RATES


def row(label, stage, i):
    sign = 1 if label == "all_4ms" else -1
    a = sign * (0.75 + i)
    terms = {k: 0.0 for k in RATES}
    terms.update(spin=a + 0.1, hip=-0.1)
    return dict(
        label=label,
        mu=0.9,
        stage=stage,
        case=i,
        rate=0.36,
        angle=a,
        **terms,
        other=-0.1,
        angle_residual=0.0,
        impulse_residual=1.0e-5,
        torque_residual=1e-12,
        momentum0=sign * 0.5,
        momentum_end=sign * 0.2,
        impulse=-sign * 0.3,
        error=sign * (1.75 + i),
        impulse_cancel=1.5,
    )


class Review(unittest.TestCase):
    def test_sign_not_magnitude(self):
        a = [row(k, "later", i) for k in ("all_4ms", "nominal") for i in (0, 1)]
        x = summarize(a)
        self.assertEqual(x["count"], 4)
        self.assertEqual(x["outside"], 2)
        self.assertAlmostEqual(x["mean_abs_angle"], 1.25)
        self.assertEqual(x["motion_with_entry"], 4)
        self.assertEqual(x["motion_with_spin"], 4)
        self.assertEqual(x["braking_impulse"], 4)
        p = paired(a)
        self.assertEqual([r["delta_angle"] for r in p], [1.5, 3.5])
        self.assertTrue(all(r["spin_flip"] == r["motion_flip"] == 1 for r in p))
        for damaged in [a[:-1], a + [a[0]]]:
            with self.assertRaises(ValueError):
                paired(damaged)
        b = deepcopy(a)
        b[0]["spin"] += 1.0
        with self.assertRaises(ValueError):
            paired(b)
