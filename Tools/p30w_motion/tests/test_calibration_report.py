"""Holdout reports preserve native clocks, unique releases and missing evidence."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
if importlib.util.find_spec("mujoco") is None:
    raise unittest.SkipTest("Requires the p30-sim2sim Python")

from dynamics import load_model
from replay import IMU_FIELDS, TARGET_FIELDS
from test_command_dynamics import NAMES, model_fixture

if importlib.util.find_spec("calibration_report"):
    from calibration_report import evaluate
else:
    evaluate = None

MS = 1_000_000
BOARD = 1_795_000_000_000_000_001
HIP = NAMES[0]


def holdout():
    state = BOARD + np.arange(1, 240, 2, dtype=np.int64) * MS
    target = state - MS
    imu = BOARD + np.arange(0, 240, 4, dtype=np.int64) * MS
    mit = np.zeros((len(target), 16, 7))
    mit[:, :, 5] = 20
    mit[80:, 0, 2] = 1
    feedback = np.zeros((len(state), 16))
    dq = feedback.copy()
    dq[state >= BOARD + 171 * MS, 0] = 0.5
    imu_values = np.zeros((len(imu), 10))
    imu_values[:, 9] = 1

    def host(t):
        return t - BOARD + 1000 * MS

    window = {
        "t0_ns": state[0],
        "t1_ns": state[-1],
        "send_ns": state,
        "mono_ns": host(state),
        "raw_imu_send_ns": imu,
        "raw_imu_mono_ns": host(imu),
        "raw_imu": imu_values,
        "raw_target_send_ns": target,
        "raw_target_mono_ns": host(target),
        "raw_target": mit,
        "q": feedback,
        "dq": dq,
        "tau": feedback.copy(),
        "joint_names": np.asarray(NAMES),
        "target_fields": np.asarray(TARGET_FIELDS),
        "imu_fields": np.asarray(IMU_FIELDS),
    }
    change = {"joint": HIP, "field": "effort", "send_ns": int(target[80]), "mono_ns": int(host(target[80]))}
    event = {
        "id": "000001",
        "changes": [change],
        "start_mono_ns": int(host(target[0])),
        "end_mono_ns": int(host(state[-1])) + 1,
    }
    return {"session": "holdout-1", "split": "holdout", "event": event, "window": window}


def profile(calibrated=False):
    parameters = {n: {"delay_ms": 0, "extra_damping_nm_s_rad": 0} for n in NAMES}
    if calibrated:
        parameters[HIP]["delay_ms"] = 6
    return {
        "status": "fitted" if calibrated else "insufficient_excitation",
        "diagnostics": {},
        "calibrated_joints": [HIP] if calibrated else [],
        "training_sessions": ["train-1"],
        "parameters": parameters,
    }


class HoldoutReport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "results"
        self.out.mkdir()
        self.assertIsNotNone(evaluate, "Missing calibration holdout evaluator")

    def records(self, name):
        with (self.out / name).open() as stream:
            return list(csv.DictReader(stream))

    def test_no_events_writes_all_axes_and_null_measurements(self):
        missing = {
            "session": "blank",
            "split": "holdout",
            "event": {"id": "no_events", "changes": []},
            "window": None,
            "reason": "no_comparable_commands",
        }
        result = evaluate(None, profile(), [missing], self.out)
        self.assertEqual(result["status"], "no_holdout_data")
        self.assertEqual(result["window_counts"]["windows"], 0)
        self.assertEqual(result["window_counts"]["missing"], 0)
        rows = self.records("per_joint.csv")
        self.assertEqual([r["joint"] for r in rows], NAMES)
        for row in rows:
            self.assertEqual(row["real_estimated"], "0")
            self.assertEqual(row["real_delay_median_ms"], "")
            self.assertEqual(row["calibrated_q_rmse_rad"], "")
        self.assertEqual(self.records("releases.csv"), [])
        self.assertIn("no_comparable_commands", (self.out / "windows.jsonl").read_text())
        self.assertIn("RR_foot_joint", (self.out / "report.md").read_text())

    def test_gap_retains_measured_delay_and_bounds_without_synthetic_model_rows(self):
        record = holdout()
        record["window"].update(dynamics_eligible=False, dynamics_reason="missing_imu")
        result = evaluate(None, profile(), [record], self.out)
        self.assertEqual(result["status"], "no_eligible_holdout")
        (row,) = self.records("releases.csv")
        self.assertEqual((row["real_lower_ms"], row["real_upper_ms"]), ("9.0", "11.0"))
        self.assertEqual((row["factory_status"], row["calibrated_status"]), ("ineligible", "unfitted"))
        self.assertEqual(row["factory_delay_ms"], "")
        hip = self.records("per_joint.csv")[0]
        self.assertEqual((hip["real_estimated"], hip["real_unmeasurable"]), ("1", "0"))

    def test_overlapping_windows_count_native_samples_and_releases_only_once(self):
        robot = load_model(model_fixture(Path(self.temp.name)))
        robot.model.opt.gravity[:] = 0
        a = holdout()
        b = dict(a, event=dict(a["event"], id="000002"))
        result = evaluate(robot, profile(True), [a, b], self.out)
        self.assertEqual(result["status"], "compared", (self.out / "windows.jsonl").read_text())
        item, duplicate = [json.loads(line) for line in (self.out / "windows.jsonl").read_text().splitlines()]
        self.assertEqual(item.get("t0_ns"), BOARD + 41 * MS)
        self.assertEqual(item.get("t1_ns"), BOARD + 239 * MS)
        self.assertEqual(item.get("initial_sample_age_ns"), {"state": 0, "target": MS, "imu": MS})
        self.assertGreater(item["factory"]["counts"]["joint"], 50)
        self.assertGreater(item["factory"]["counts"]["imu"], 25)
        self.assertEqual(result["factory"]["counts"], item["factory"]["counts"])
        self.assertEqual(result["calibrated"]["counts"], result["factory"]["counts"])
        self.assertEqual(duplicate["unique_counts"], {"joint": 0, "imu": 0})
        self.assertIn("orientation_rmse_deg", result["calibrated"]["imu"])
        (row,) = self.records("releases.csv")
        self.assertEqual(row["split"], "holdout")
        self.assertEqual(float(row["real_delay_ms"]), 11)
        self.assertEqual(row["factory_status"], "estimated")
        self.assertEqual(row["calibrated_status"], "estimated")
        self.assertGreater(float(row["calibrated_delay_ms"]), float(row["factory_delay_ms"]))
        self.assertEqual(float(row["calibrated_lower_ms"]), float(row["calibrated_delay_ms"]) - 2)
        hip = self.records("per_joint.csv")[0]
        self.assertEqual(hip["release_count"], "1")
        self.assertGreater(float(hip["factory_dq_rmse_rad_s"]), 0)
        self.assertNotEqual(hip["factory_dq_rmse_rad_s"], hip["calibrated_dq_rmse_rad_s"])
        self.assertIsInstance(json.loads((self.out / "report.json").read_text())["factory"], dict)

    def test_archive_without_releases_scores_factory_only(self):
        robot = load_model(model_fixture(Path(self.temp.name)))
        record = holdout()
        record["event"]["changes"] = []
        result = evaluate(robot, profile(), [record], self.out)
        self.assertEqual(result["status"], "factory_only", (self.out / "windows.jsonl").read_text())
        self.assertIsNone(result["calibrated"])
        hip = self.records("per_joint.csv")[0]
        self.assertEqual(hip["calibrated_q_rmse_rad"], "")
        self.assertEqual(hip["release_count"], "0")
        self.assertTrue(hip["factory_q_rmse_rad"])

    def test_identified_factory_optimum_has_a_heldout_candidate_score(self):
        robot = load_model(model_fixture(Path(self.temp.name)))
        robot.model.opt.gravity[:] = 0
        frozen = profile()
        frozen.update(
            status="factory_confirmed",
            identified_factory_joints=[HIP],
            diagnostics={"by_joint": {HIP: {"status": "factory_best"}}},
        )
        result = evaluate(robot, frozen, [holdout()], self.out)
        self.assertEqual(result["status"], "compared")
        self.assertEqual(result["factory"], result["calibrated"])
        (row,) = self.records("releases.csv")
        self.assertEqual(row["calibrated_status"], "estimated")
        self.assertEqual(row["factory_delay_ms"], row["calibrated_delay_ms"])
        self.assertIn("原厂参数", (self.out / "report.md").read_text())

    def test_changed_channel_is_visible_and_has_no_paired_latency_error(self):
        robot = load_model(model_fixture(Path(self.temp.name)))
        robot.model.opt.gravity[:] = 0
        record = holdout()
        w = record["window"]
        w["dq"][:] = 0
        w["q"][w["send_ns"] >= BOARD + 171 * MS, 0] = 0.02
        evaluate(robot, profile(True), [record], self.out)
        (row,) = self.records("releases.csv")
        self.assertEqual(row["real_channel"], "q")
        self.assertEqual(row["factory_channel"], "dq")
        self.assertEqual(row["factory_comparison"], "different_channel")
        self.assertEqual(row["calibrated_minus_real_ms"], "")
        self.assertEqual(self.records("per_joint.csv")[0]["paired_release_count"], "0")

    def test_missing_declared_window_and_other_scored_window_report_incomplete_coverage(self):
        robot = load_model(model_fixture(Path(self.temp.name)))
        rec = holdout()
        missing = dict(
            rec, event=dict(rec["event"], id="000002", changes=[]), window=None, reason="missing_window"
        )
        result = evaluate(robot, profile(), [rec, missing], self.out)
        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["window_counts"]["missing"], 1)
        self.assertGreater(result["factory"]["counts"]["joint"], 0)

    def test_rejects_training_id_inside_recorded_profile_split(self):
        rec = dict(holdout(), session="train-1")
        frozen = dict(profile(), training_sessions=[{"id": "train-1", "source_kind": "synthetic"}])
        robot = load_model(model_fixture(Path(self.temp.name)))
        with self.assertRaisesRegex(ValueError, "Training"):
            evaluate(robot, frozen, [rec], self.out)

    def test_missing_receipt_stamp_never_substitutes_board_time_in_evidence(self):
        rec = holdout()
        del rec["event"]["changes"][0]["mono_ns"]
        rec["window"].update(dynamics_eligible=False, dynamics_reason="missing_imu")
        evaluate(None, profile(), [rec], self.out)
        (row,) = self.records("releases.csv")
        self.assertEqual(int(row["command_ns"]), BOARD + 160 * MS)
        self.assertEqual(row["command_mono_ns"], "")
        self.assertEqual(float(row["real_delay_ms"]), 11)

    def test_all_sixteen_legs_and_wheels_retain_distinct_delays_after_reordering(self):
        rec = holdout()
        w = rec["window"]
        w["dq"][:] = 0
        w["raw_target"][80:, :, 2] = 1
        raw = rec["event"]["changes"][0]
        rec["event"]["changes"] = [dict(raw, joint=name) for name in NAMES]
        for j in range(16):
            w["dq"][w["send_ns"] >= BOARD + (163 + 2 * j) * MS, j] = 0.25
        w["joint_names"] = w["joint_names"][::-1]
        for field in ("q", "dq", "tau", "raw_target"):
            w[field] = w[field][:, ::-1]
        w.update(dynamics_eligible=False, dynamics_reason="missing_imu")
        evaluate(None, profile(), [rec], self.out)
        releases = {row["joint"]: row for row in self.records("releases.csv")}
        self.assertEqual(set(releases), set(NAMES))
        for j, row in enumerate(self.records("per_joint.csv")):
            name = NAMES[j]
            with self.subTest(joint=name):
                self.assertEqual(row["joint"], name)
                self.assertEqual(row["real_estimated"], "1")
                self.assertEqual(float(row["real_delay_median_ms"]), 3 + 2 * j)
                event = releases[name]
                self.assertEqual(float(event["real_lower_ms"]), 1 + 2 * j)
                self.assertEqual(float(event["real_upper_ms"]), 3 + 2 * j)


if __name__ == "__main__":
    unittest.main()
