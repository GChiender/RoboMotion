import unittest
from validation import read, HERE


class Assess(unittest.TestCase):
    def test_phase_pairs(self):
        from assess import pair_angles
        import numpy as np

        p = [179.0, -179.0, *([0.0] * 10)]
        z = pair_angles(p)
        self.assertEqual(len(z), 66)
        self.assertAlmostEqual(z[0][2], -2.0)
        shifted = pair_angles(np.asarray(p) + 54)
        np.testing.assert_allclose(
            [v[2] for v in z], [v[2] for v in shifted], atol=1e-10
        )
        with self.assertRaises(ValueError):
            pair_angles(p[:-1])
        with self.assertRaises(ValueError):
            pair_angles([float("nan"), *p[1:]])

    def test_no_mean_gate(self):
        from assess import compare_native
        import copy

        rows = read(HERE / "native/windows.json")
        old = [r for r in rows if r["version"] == "v02"]
        new = [r for r in rows if r["version"] == "v031"]
        self.assertEqual(compare_native(old, new), [])
        changed = copy.deepcopy(new)
        changed[-1]["wheel"] = old[-1]["wheel"]
        changed[0]["relative_deg"] = float("nan")
        self.assertCountEqual(
            compare_native(old, changed), ["D07.wheel", "D04.relative_deg"]
        )
        with self.assertRaises(ValueError):
            compare_native(old, new[:3])
        with self.assertRaises(ValueError):
            compare_native(old, list(reversed(new)))

    def test_evidence(self):
        from assess import evidence
        import tempfile, hashlib
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            f = p / "file.csv"
            f.write_bytes(b"1")
            src = {f.name: hashlib.sha256(b"1").hexdigest()}
            self.assertEqual(evidence(p, src), 1)
            f.write_bytes(b"2")
            with self.assertRaises(ValueError):
                evidence(p, src)

    def test_ablation(self):
        from assess import stop_guard

        x = stop_guard()
        self.assertEqual(len(x), 4)
        for row in x:
            self.assertGreater(row["before"], 0)
            self.assertEqual(row["after"], 0)
            self.assertGreater(row["hits"], 0)
