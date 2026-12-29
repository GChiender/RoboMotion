from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, unittest, subprocess
import numpy as np
from review import ROOT, BASE, load_trace, rows
from offline_turn import parse


class Commands(unittest.TestCase):
    def test_pair_and_example(self):
        a = parse(["--roundtrip", "-1080"])
        self.assertEqual((a.roundtrip, a.mu, a.hz), (-1080, 0.7, 200))
        self.assertEqual(parse(["--example", "long20"]).hz, 200)
        self.assertEqual(parse(["--example", "long20", "--hz", "50"]).hz, 50)

    def invoke(self, path, *args, code=0):
        cmd = [
            "bash",
            str(ROOT / "simulate.sh"),
            *args,
            "--output",
            path.name,
            "--json",
        ]
        q = subprocess.run(
            cmd,
            cwd=path.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=140,
        )
        self.assertEqual(q.returncode, code, q.stderr + q.stdout[:600])
        if code == 2:
            return
        data = json.loads(q.stdout)
        self.assertEqual(data, json.loads((path / "report.json").read_text()))
        self.assertFalse(data["hardware"] or data["training"])
        self.assertEqual(data["all_pass"], code == 0)
        return data

    def identical(self, a, b):
        x = load_trace(a)
        y = load_trace(b)
        self.assertEqual(x.keys(), y.keys())
        for k in x:
            self.assertEqual(x[k].shape, y[k].shape)
            self.assertEqual(x[k].dtype, y[k].dtype)
            self.assertTrue(x[k].tobytes() == y[k].tobytes(), k)

    def test_single_and_refusal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"
            x = self.invoke(path, "--angle", "-60")
            self.assertAlmostEqual(
                x["records"][0]["metrics"]["final_deg"], -60.077, places=3
            )
            self.invoke(path, "--angle", "60", code=2)
            self.assertEqual(x, json.loads((path / "report.json").read_text()))
            self.identical(path / "motion.npz", BASE / "stand200/single_0.7_-60_1.npz")

    def test_movement_without_reinitialization(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "two"
            data = self.invoke(path, "--roundtrip", "-1080")
            self.assertEqual([a["goal"] for a in data["records"]], [-1080, 1080])
            self.assertAlmostEqual(
                data["net_deg"],
                float(
                    next(
                        r["net_deg"]
                        for r in rows(BASE / "stand200/nominal.csv")
                        if r["part"] == "2"
                        and r["mu"] == "0.7"
                        and r["target"] == "1080"
                    )
                ),
            )
            for i in (1, 2):
                self.identical(
                    path / f"motion_{i}.npz", BASE / f"stand200/pair_0.7_-1080_{i}.npz"
                )

    def test_failed_and_corrected_exposed(self):
        with TemporaryDirectory() as tmp:
            legacy = self.invoke(
                Path(tmp) / "legacy", "--example", "long20", "--hz", "50", code=1
            )
            self.assertGreater(legacy["records"][0]["metrics"]["error"], 2)
            fresh = self.invoke(Path(tmp) / "fine", "--example", "long20")
            self.assertAlmostEqual(
                fresh["records"][0]["metrics"]["error"], 1.364279, places=5
            )
            self.assertEqual(
                fresh["records"][0]["metrics"]["packet_hash"],
                rows(BASE / "fine_probe/focus_0000.csv")[-1]["packet_hash"],
            )
