"""Offline same-command physics and continuity regressions, run in the MuJoCo interpreter."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

if importlib.util.find_spec("mujoco") is None:
    raise unittest.SkipTest("Requires the p30-sim2sim Python")

import mujoco as mj

HERE = Path(__file__).resolve().parents[1]
NAMES = [
    f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR") for part in ("hip", "thigh", "calf", "foot")
]


def model_fixture(root):
    """A mesh-free 16-hinge test robot sharing the vendor joint and IMU conventions."""
    folder = root / "share/latentos_assets/robot/P30W/C0/Test"
    folder.mkdir(parents=True)
    limits = root / "share/latentos_config/robot/P30W/C0/Test/robot/joint_info.yaml"
    limits.parent.mkdir(parents=True)
    limits.write_text(
        json.dumps({"config": [{"name": n, "scale": 1, "physical_limits": {"effort": 20}} for n in NAMES]})
    )
    urdf = folder / "table.urdf"
    robot = ET.Element("robot", name="p30w_test")
    positions = {"FL": ".3 .15 -.12", "RL": "-.3 .15 -.12", "FR": ".3 -.15 -.12", "RR": "-.3 -.15 -.12"}
    for name in ["base_link", *(joint[:-6] for joint in NAMES)]:
        link = ET.SubElement(robot, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value="1")
        ET.SubElement(inertial, "inertia", ixx=".01", iyy=".01", izz=".01", ixy="0", ixz="0", iyz="0")
        col = ET.SubElement(link, "collision")
        shape = ET.SubElement(col, "geometry")
        ET.SubElement(shape, "box", size=".1 .1 .1")
        if name != "base_link":
            leg, part = name.split("_")
            parent = {
                "hip": "base_link",
                "thigh": leg + "_hip",
                "calf": leg + "_thigh",
                "foot": leg + "_calf",
            }
            joint = ET.SubElement(robot, "joint", name=name + "_joint", type="revolute")
            ET.SubElement(joint, "parent", link=parent[part])
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz=positions[leg] if part == "hip" else "0 0 -.12")
            ET.SubElement(joint, "axis", xyz="0 1 0")
            ET.SubElement(joint, "limit", lower="-3", upper="3", effort="20", velocity="20")
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", fusestatic="false")
    ET.ElementTree(robot).write(urdf)
    imported = mj.MjModel.from_xml_path(str(urdf))
    mj.mj_saveLastXML(str(urdf.with_suffix(".xml")), imported)
    native = ET.parse(urdf.with_suffix(".xml"))
    native.find("compiler").set("eulerseq", "XYZ")
    defaults = ET.SubElement(native.getroot(), "default")
    cls = ET.SubElement(defaults, "default", {"class": "collision"})
    ET.SubElement(cls, "geom", contype="1", conaffinity="0")
    base = native.find("worldbody/body")
    ET.SubElement(base, "freejoint")
    ET.SubElement(base, "site", name="imu")
    sensor = ET.SubElement(native.getroot(), "sensor")
    for tag, name in (("gyro", "body-angular-velocity"), ("accelerometer", "body-linear-acceleration")):
        ET.SubElement(sensor, tag, name=name, site="imu")
    ET.SubElement(sensor, "framequat", name="body-orientation", objtype="site", objname="imu")
    motors = ET.SubElement(native.getroot(), "actuator")
    for name in NAMES:
        ET.SubElement(motors, "motor", name="motor_" + name, joint=name)
    native.write(urdf.with_suffix(".xml"))
    (folder / "scene.xml").write_text(
        '<mujoco><include file="table.xml"/><worldbody>'
        '<geom name="floor" type="plane" size="0 0 .1"/>'
        "</worldbody></mujoco>"
    )
    return urdf


def window():
    base = 1796000000000000000
    state = base + np.arange(13, dtype=np.int64) * 2_000_000
    target = state - 130_000
    imu = base + np.arange(6, dtype=np.int64) * 5_000_000 - 300_000
    mit = np.zeros((len(target), 16, 7))
    mit[:, :, 5] = 20
    mit[:, :, 6] = np.arange(len(target))[:, None]
    mit[4:, 3, 2] = 50  # feed-forward step between regular integrator ticks
    mit[7:, 3, 2] = -4
    raw_imu = np.zeros((len(imu), 10))
    raw_imu[:, 2], raw_imu[:, 9] = 9.81, 1
    return {
        "t0_ns": state[0],
        "t1_ns": state[-1],
        "send_ns": state,
        "mono_ns": state - base + 1_000_000,
        "q": np.zeros((len(state), 16)),
        "dq": np.zeros((len(state), 16)),
        "tau": np.zeros((len(state), 16)),
        "raw_target_send_ns": target,
        "raw_target_mono_ns": target - base + 1_000_000,
        "raw_target": mit,
        "raw_imu_send_ns": imu,
        "raw_imu_mono_ns": imu - base + 1_000_000,
        "raw_imu": raw_imu,
        "joint_names": np.array(NAMES),
        "target_fields": np.array(
            ["position", "velocity", "effort", "stiffness", "damping", "max_effort", "heart"]
        ),
        "imu_fields": np.array(["ax", "ay", "az", "wx", "wy", "wz", "qx", "qy", "qz", "qw"]),
    }


class CommandDynamics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.urdf = model_fixture(self.root)

    def invoke(self, w, label):
        file = self.root / (label + ".npz")
        out = self.root / label
        np.savez(file, **w)
        command = [
            sys.executable,
            str(HERE / "dynamics.py"),
            "--urdf",
            str(self.urdf),
            "--window",
            str(file),
            "--out",
            str(out),
        ]
        return subprocess.run(command, check=False, capture_output=True, text=True), out

    def success(self, w, label):
        result, out = self.invoke(w, label)
        self.assertEqual(result.returncode, 0, result.stderr)
        with np.load(out / "sim.npz", allow_pickle=False) as archive:
            sim = dict(archive)
        return sim, json.loads((out / "metrics.json").read_text())

    def test_commands_change_at_issue_time_and_cannot_observe_future_feedback(self):
        w = window()
        w["raw_target"][:, 0, 3:5] = (15, 0.8)
        stepped, metrics = self.success(w, "step")
        edge = w["raw_target_send_ns"][4]
        i = stepped["t_ns"].tolist().index(edge)
        self.assertEqual((stepped["tau"][i - 1, 3], stepped["tau"][i, 3]), (0, 20))
        self.assertEqual(stepped["tau"][stepped["t_ns"].tolist().index(w["raw_target_send_ns"][7]), 3], -4)
        w["q"][1:, 3] = 0.15
        w["dq"][1:, 3] = 2
        w["q"][1:, 0], w["dq"][1:, 0] = 0.2, -1
        w["raw_imu"][1:, 0] = 3
        w["raw_imu"][1:, 5] = 1
        changed_feedback, scored = self.success(w, "different_measurements")
        for field in ("q", "dq", "tau", "acc", "gyro", "quat_xyzw"):
            np.testing.assert_array_equal(stepped[field], changed_feedback[field])
        for k in ("q_rmse_rad", "dq_rmse_rad_s"):
            self.assertNotEqual(
                metrics["by_joint"]["FL_foot_joint"][k], scored["by_joint"]["FL_foot_joint"][k]
            )
        self.assertNotEqual(metrics["imu"]["acc_vector_rmse_m_s2"], scored["imu"]["acc_vector_rmse_m_s2"])
        w["raw_target"][:, :, 2] = 0
        held, _ = self.success(w, "held")
        self.assertGreater(abs(held["dq"][-1, 3] - stepped["dq"][-1, 3]), 0.01)

    def test_named_pd_targets_use_current_simulated_position_and_velocity(self):
        w = window()
        w["q"][0, 0], w["dq"][0, 0] = 0.2, -0.1
        w["raw_target"][:, 0, :6] = (0.3, 0.4, 0.5, 10, 1.5, 20)
        w["raw_target"][4:, 0, 5] = 0.25
        # Reverse all joint columns and target field columns, as independently named payloads permit.
        w["joint_names"] = w["joint_names"][::-1]
        for key in ("q", "dq", "tau", "raw_target"):
            w[key] = w[key][:, ::-1]
        w["target_fields"] = w["target_fields"][::-1]
        w["raw_target"] = w["raw_target"][:, :, ::-1]
        sim, metrics = self.success(w, "target")
        self.assertEqual(sim["joint_names"][0], "FL_hip_joint")
        self.assertAlmostEqual(sim["tau"][0, 0], 2.25)
        i = sim["t_ns"].tolist().index(w["raw_target_send_ns"][4])
        self.assertAlmostEqual(sim["tau"][i, 0], 0.25)
        self.assertEqual(metrics["counts"], {"joint": 12, "imu": 4})

    def test_no_future_torque_in_sample_just_before_off_grid_command(self):
        w = window()
        # Two feedback rows arrive inside the last integration substep before each torque change.
        # The force transducer reports precisely the old torque until the actual publication.
        w["send_ns"][[4, 7]] -= 200_000
        w["mono_ns"][[4, 7]] -= 200_000
        w["tau"][5:8, 3] = 20
        w["tau"][8:, 3] = -4
        _, metrics = self.success(w, "before_edge")
        self.assertEqual(metrics["by_joint"]["FL_foot_joint"]["tau_rmse_reported_vs_model_nm"], 0.0)

    def test_incomplete_or_discontinuous_inputs_are_ineligible(self):
        for kind in (
            "clock_reset",
            "tail_missing",
            "stale_imu",
            "invalid_target",
            "epoch",
            "encoder_jump",
            "missing",
            "truncated",
            "late_init",
            "tied_later_packet",
            "motor_error",
            "motor_state",
        ):
            with self.subTest(kind=kind):
                w = window()
                if kind == "clock_reset":
                    w["raw_target_send_ns"][5] = w["raw_target_send_ns"][4]
                if kind == "tail_missing":
                    for k in ("raw_target", "raw_target_send_ns", "raw_target_mono_ns"):
                        w[k] = w[k][:4]
                if kind == "stale_imu":
                    w["raw_imu_send_ns"] = w["raw_imu_send_ns"] - 20_000_000
                if kind == "invalid_target":
                    w["target_valid"] = np.arange(len(w["raw_target"])) != 3
                if kind == "epoch":
                    w["imu_epoch"] = (np.arange(len(w["raw_imu"])) > 2).astype(int)
                if kind == "encoder_jump":
                    w["q"][4:, 3] = 2 * np.pi
                if kind == "missing":
                    del w["raw_imu"]
                if kind == "truncated":
                    w["raw_target"] = w["raw_target"][:, :, :2]
                if kind == "late_init":
                    w["raw_target_mono_ns"] = w["raw_target_mono_ns"] + 1_000_000
                if kind == "tied_later_packet":
                    w["raw_imu_mono_ns"][0] = w["mono_ns"][0]
                    w["raw_imu_order"] = np.arange(len(w["raw_imu"])) + 3
                    w["state_order"] = np.arange(len(w["q"]))
                if kind == "motor_error":
                    w["err_num"] = np.zeros_like(w["q"], dtype=int)
                    w["err_num"][5, 7] = 1
                if kind == "motor_state":
                    w["state_num"] = np.full_like(w["q"], 4096, dtype=int)
                    w["state_num"][5, 7] = 0
                result, out = self.invoke(w, kind)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertFalse((out / "sim.npz").exists())

    def test_mismatched_dynamics_companion_is_a_configuration_error(self):
        native = ET.parse(self.urdf.with_suffix(".xml"))
        native.find("worldbody/body/inertial").set("mass", "42")
        native.write(self.urdf.with_suffix(".xml"))
        result, out = self.invoke(window(), "wrong_model")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse((out / "sim.npz").exists())
