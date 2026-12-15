"""URDF replay checks. Run with the workstation p30-sim2sim interpreter."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np


if importlib.util.find_spec("mujoco") is None:
    raise unittest.SkipTest("MuJoCo tests run with the p30-sim2sim Python environment")

HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("motion_urdf_replay", HERE / "replay.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)
NAMES = [
    f"{leg}_{joint}_joint" for leg in ("FL", "RL", "FR", "RR") for joint in ("hip", "thigh", "calf", "foot")
]


def write_test_urdf(path):
    robot = ET.Element("robot", name="test_p30w")
    ET.SubElement(robot, "link", name="base_link")
    for leg in ("FL", "RL", "FR", "RR"):
        parent = "base_link"
        for kind in ("hip", "thigh", "calf", "foot"):
            name = leg + "_" + kind
            link = ET.SubElement(robot, "link", name=name)
            collision = ET.SubElement(link, "collision")
            ET.SubElement(ET.SubElement(collision, "geometry"), "cylinder", radius=".025", length=".08")
            joint = ET.SubElement(robot, "joint", name=name + "_joint", type="revolute")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz="0 0 -.12")
            ET.SubElement(joint, "axis", xyz="0 1 0")
            ET.SubElement(joint, "limit", lower="-4", upper="4", effort="20", velocity="20")
            parent = name
    ET.ElementTree(robot).write(path, encoding="utf-8")


def chunk(first=True, run=1, clock=100):
    # Deliberately shuffled recording order. The URDF's joint IDs differ as well.
    names = NAMES[3:] + NAMES[:3]
    q = np.zeros((2, 16))
    q[1, names.index("FL_hip_joint")] = 0.3
    target = np.zeros((2, 16, 7))
    target[0, names.index("FL_hip_joint"), :5] = (0.2, 0.4, 0, 5, 1)
    target[0, names.index("RL_hip_joint"), 0] = 0.8
    target[1] = np.nan
    imu = np.zeros((2, 10))
    imu[0, 2], imu[0, 9] = 9.80665, 1
    imu[1] = np.nan
    return dict(
        send_ns=np.array([clock, clock + 2_000_000], dtype=np.int64),
        mono_ns=np.array([clock, clock + 2_000_000], dtype=np.int64),
        run_id=np.int64(run),
        sequence_start=np.array([first, False]),
        q=q,
        dq=q * 0,
        tau=q * 0,
        imu=imu,
        imu_valid=np.array([True, False]),
        target=target,
        target_valid=np.array([True, False]),
        cmd=np.array([[0.1, 0, 0], [np.nan] * 3]),
        cmd_valid=np.array([True, False]),
        err_num=np.zeros((2, 16), dtype=int),
        joint_names=np.array(names),
        target_fields=np.array("position velocity effort stiffness damping max_effort heart".split()),
        imu_fields=np.array("ax ay az wx wy wz qx qy qz qw".split()),
    )


class ReplayChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prepared = self.root / "prepare"
        self.inputs = self.prepared / "segments"
        self.inputs.mkdir(parents=True)
        self.urdf = self.root / "test.urdf"
        write_test_urdf(self.urdf)

    def write(self, i, data):
        np.savez_compressed(self.inputs / f"{i:06}.npz", **data)

    def compare(self):
        out = self.root / "comparison"
        replay.compare(self.prepared, out, self.urdf)
        return out

    def test_named_joint_tracking_and_gaps(self):
        self.write(1, chunk())
        self.write(2, chunk(first=False, clock=4_000_100))
        self.write(3, chunk(run=2, clock=5))
        out = self.compare()
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual((summary["rows"], summary["sequences"], summary["valid_imu_rows"]), (6, 2, 3))
        with np.load(out / "segments/000001.npz", allow_pickle=False) as result:
            i = result["joint_names"].tolist().index("FL_hip_joint")
            self.assertEqual(result["q"][1, i], 0.3)
            self.assertEqual(result["q_target_minus_feedback_rad"][0, i], 0.2)
            off = result["joint_names"].tolist().index("RL_hip_joint")
            self.assertTrue(np.isnan(result["q_target_minus_feedback_rad"][0, off]))
            self.assertTrue(np.isnan(result["wheel_target_base_m"][1]).all())
            self.assertGreater(
                np.linalg.norm(result["wheel_fk_base_m"][1, 0] - result["wheel_fk_base_m"][0, 0]), 0.03
            )
            np.testing.assert_allclose(result["gravity_residual_m_s2"][0], 0, atol=1e-9)
            self.assertTrue(np.isnan(result["gravity_residual_m_s2"][1]).all())
            self.assertEqual(result["sequence_id"].tolist(), [1, 1])
        with np.load(out / "segments/000002.npz", allow_pickle=False) as result:
            self.assertEqual(result["sequence_id"].tolist(), [1, 1])
        with np.load(out / "segments/000003.npz", allow_pickle=False) as result:
            self.assertEqual(result["sequence_id"].tolist(), [2, 2])
        with (out / "joint_metrics.csv").open() as f:
            table = {r["joint"]: r for r in csv.DictReader(f)}
        self.assertEqual(int(table["FL_hip_joint"]["position_valid_rows"]), 3)
        self.assertAlmostEqual(float(table["FL_hip_joint"]["position_rmse_rad"]), 0.2)
        self.assertEqual(int(table["RL_hip_joint"]["position_valid_rows"]), 0)
        with self.assertRaises(FileExistsError):
            self.compare()

    def test_normal_entrypoint_creates_plot_with_breaks(self):
        self.write(1, chunk())
        self.write(2, chunk(run=2, clock=9_000_000))
        output = self.root / "plot-replay"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "replay.py"),
                str(self.prepared),
                str(output),
                "--urdf",
                str(self.urdf),
            ],
            check=True,
            capture_output=True,
        )
        self.assertEqual((output / "quicklook.png").read_bytes()[:8], bytes.fromhex("89504e470d0a1a0a"))
        # A stride can skip the missing observation or a gap, so inspect the
        # underlying plot spans directly using the same Matplotlib interpreter.
        script = """import importlib.util, pathlib, sys
p = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('plot_motion', p)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)
info,t,y,spans,_,_ = plot.read_curves(pathlib.Path(sys.argv[2]), budget=2)
assert info['sequences'] == 2 and len(t) == 3
assert spans[0,0] != spans[1,0]
assert spans[0,1] != spans[1,1] and spans[1,1] != spans[2,1]
"""
        subprocess.run(
            ["/usr/bin/python3", "-IB", "-c", script, str(HERE / "plot_replay.py"), str(output)],
            check=True,
            capture_output=True,
        )

    def test_known_gap_masks_are_preserved(self):
        interrupted = chunk()
        interrupted["joint_observation_valid"] = np.array([False, True])
        interrupted["motion_valid"] = np.zeros(2, dtype=bool)
        self.write(1, interrupted)
        out = self.compare()
        result = json.loads((out / "summary.json").read_text())
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["valid_joint_rows"], 1)
        self.assertEqual(result["paired_rows"], 0)
        self.assertEqual(result["gravity_valid_rows"], 0)
        with np.load(out / "segments/000001.npz", allow_pickle=False) as block:
            self.assertFalse(block["motion_valid"].any())
            self.assertFalse(block["joint_observation_valid"][0])
            self.assertTrue(np.isnan(block["wheel_fk_base_m"][0]).all())
            self.assertTrue(np.isnan(block["gravity_residual_m_s2"][0]).all())
            self.assertTrue(np.isnan(block["dq_target_minus_feedback_rad_s"][0]).all())
            self.assertTrue(np.isnan(block["q_target_minus_feedback_rad"][0]).all())
            self.assertTrue(np.isfinite(block["wheel_fk_base_m"][1]).all())

    def test_wrong_mapping_is_explicit(self):
        data = chunk()
        data["joint_names"][5] = data["joint_names"][0]
        self.write(1, data)
        with self.assertRaisesRegex(ValueError, "joint_names"):
            self.compare()

    def test_unmarked_clock_reversal_rejected(self):
        self.write(1, chunk())
        self.write(2, chunk(first=False))
        with self.assertRaisesRegex(ValueError, "clock"):
            self.compare()
