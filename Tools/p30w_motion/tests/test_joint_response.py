"""Offline scenarios. Clocks, commands and threshold crossings are prescribed independently."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from joint_response import estimate_response
except ModuleNotFoundError as error:
    if error.name != "joint_response":
        raise
    estimate_response = None

MS = 1_000_000
BOARD = 1_790_000_000_000_000_777
NAMES = ["FL_hip_joint", "FR_foot_joint"]
FIELDS = ["position", "velocity", "effort", "stiffness", "damping", "max_effort", "heart"]


def recording():
    state_t = BOARD + np.arange(1, 164, 2, dtype=np.int64) * MS
    target_t = BOARD + np.arange(0, 164, 2, dtype=np.int64) * MS
    target = np.zeros((len(target_t), 2, 7))
    target[:, :, 3:6] = [10, 2, 10]
    target[:, :, 6] = np.arange(len(target_t))[:, None]
    return dict(
        send_ns=state_t, q=np.zeros((len(state_t), 2)), dq=np.zeros((len(state_t), 2)),
        raw_target_send_ns=target_t, raw_target=target, target_fields=np.array(FIELDS),
        joint_names=np.array(NAMES), mono_ns=state_t - BOARD + 52 * MS,
        raw_target_mono_ns=target_t - BOARD + 53 * MS,
    )


class JointResponse(unittest.TestCase):
    def setUp(self):
        self.w = recording()
        self.event = {"id": "e001", "changes": []}

    def change(self, j=0, field="position", t=60, value=.2):
        k = FIELDS.index(field)
        i = np.where(self.w["raw_target_send_ns"] == BOARD + t * MS)[0][0]
        cmd = self.w["raw_target"]
        before = cmd[i - 1, j, k]
        cmd[i:, j, k] = value
        self.event["changes"].append(dict(joint=NAMES[j], field=field, before=float(before),
                                        after=value, send_ns=BOARD + t * MS,
                                        mono_ns=int(self.w["raw_target_mono_ns"][i])))

    def feedback(self, j=0, t=73, dq=.1):
        self.w["dq"][self.w["send_ns"] >= BOARD + t * MS, j] = dq

    def report(self, sim=None):
        self.assertIsNotNone(estimate_response, "command-to-feedback estimator is missing")
        result = estimate_response(self.w, self.event, sim)
        json.dumps(result, allow_nan=False)
        return result

    def real(self):
        return self.report()["joints"][0]["real"]

    def test_per_joint_release_and_sampled_interval(self):
        self.change()
        self.change(1, "velocity", t=74, value=-.7)
        self.feedback()
        self.feedback(1, t=83, dq=-.05)
        hip, wheel = self.report()["joints"]
        self.assertEqual([hip["command_ns"], wheel["command_ns"]], [BOARD+60*MS, BOARD+74*MS])
        self.assertEqual(hip["real"]["interval_ms"], [11, 13])
        self.assertEqual(hip["real"]["delay_ms"], 13)
        self.assertEqual(hip["real"]["first_feedback_ns"], BOARD + 73 * MS)
        self.assertGreater(hip["real"]["confirmation_ns"], hip["real"]["first_feedback_ns"])
        self.assertEqual(wheel["real"]["interval_ms"], [7, 9])

    def test_sample_straddling_command_has_zero_lower_bound(self):
        self.change()
        self.feedback(t=61)
        self.assertEqual(self.real()["interval_ms"], [0, 1])

    def test_inactive_gain_and_saturated_control_do_not_drive_joint(self):
        self.w["raw_target"][:, 0, 3] = 0
        self.change()
        self.feedback()
        self.assertEqual(self.real()["status"], "no_effective_change")
        self.setUp()
        self.w["raw_target"][:, 0, 2] = 30
        self.change()
        self.feedback()
        self.assertEqual(self.real()["status"], "no_effective_change")

    def test_preexisting_motion_disqualifies_baseline(self):
        self.change()
        self.w["dq"][:, 0] = .12
        self.feedback(dq=.5)
        self.assertEqual(self.real()["status"], "preexisting_motion")
        self.assertIsNone(self.real()["delay_ms"])

    def test_slow_ongoing_drift_cannot_accumulate_into_a_position_onset(self):
        self.change()
        self.w["dq"][:, 0] = .018
        self.w["q"][:, 0] = .018 * ((self.w["send_ns"] - BOARD) / 1e9)
        self.assertEqual(self.real()["status"], "preexisting_motion")

    def test_drift_below_observable_displacement_on_both_traces(self):
        self.change()
        t = self.w["send_ns"]
        self.w["dq"][:, 0] = .000016
        self.w["q"][:, 0] = .000016 * ((t - BOARD) / 1e9)
        sim = dict(t_ns=t, q=self.w["q"].copy(), dq=self.w["dq"].copy(),
                   joint_names=self.w["joint_names"])
        self.assertEqual(self.real()["status"], "no_response")
        self.feedback(t=73)
        sim["dq"][t >= BOARD + 69*MS, 0] = .2
        result, = self.report(sim)["joints"]
        self.assertEqual(result["real"]["interval_ms"], [11, 13])
        self.assertEqual(result["sim"]["interval_ms"], [7, 9])

    def test_flat_feedback_heartbeat_and_one_outlier_do_not_trigger(self):
        self.assertEqual(self.report()["joints"], [])
        self.change()
        self.w["dq"][36, 0] = .25
        self.assertEqual(self.real()["status"], "no_response")
        self.assertIsNone(self.real()["interval_ms"])

    def test_ambiguity_before_confirmation_censors_first_release(self):
        self.change()
        self.change(0, "position", t=74, value=.4)
        self.feedback()
        rows = self.report()["joints"]
        self.assertEqual([r["real"]["status"] for r in rows], ["ambiguous_command", "ambiguous_command"])

    def test_smooth_monotone_ramp_has_one_episode(self):
        for i in range(10):
            self.change(t=60+2*i, value=(i+1)*.01)
        # The extractor records a ramp as one onset with its actual last publication.
        self.event["changes"] = [dict(self.event["changes"][0], updates=10, final_value=.1,
                                      last_send_ns=BOARD+78*MS)]
        self.feedback()
        row, = self.report()["joints"]
        self.assertEqual(row["command_ns"], BOARD+60*MS)
        self.assertEqual(row["real"]["interval_ms"], [11, 13])

    def test_late_inactive_target_change_does_not_censor(self):
        self.w["raw_target"][:, 0, 4] = 0
        self.change()
        self.change(0, "velocity", t=74, value=1.)
        self.feedback()
        self.assertEqual(self.real()["status"], "estimated")

    def test_prior_effective_command_change_censors_overlapping_baseline(self):
        self.change(t=44)
        self.event["changes"].clear()
        self.change(t=60, value=.4)
        self.feedback()
        self.assertEqual(self.real()["status"], "ambiguous_command")

    def test_late_gap_preserves_estimate_but_gap_during_confirmation_censors(self):
        self.change()
        self.feedback()
        for t, status in [(95, "estimated"), (75, "quality_boundary")]:
            self.w["state_epoch"] = (self.w["send_ns"] >= BOARD+t*MS).astype(int)
            self.assertEqual(self.real()["status"], status)
        self.w.pop("state_epoch")
        self.w["target_valid"] = self.w["raw_target_send_ns"] != BOARD+74*MS
        self.assertEqual(self.real()["status"], "quality_boundary")

    def test_timestamp_gap_and_short_preroll(self):
        self.change()
        self.feedback()
        self.w["send_ns"][37:] += 6*MS
        self.assertEqual(self.real()["status"], "quality_boundary")
        self.setUp()
        self.change(t=8)
        self.assertEqual(self.real()["status"], "insufficient_baseline")

    def test_truncated_end_cannot_confirm_but_earlier_confirmed_estimate_stands(self):
        self.change()
        self.feedback()
        self.event["partial_after"] = True
        self.assertEqual(self.real()["interval_ms"], [11, 13])
        for key in ("send_ns","q","dq","mono_ns"):
            self.w[key] = self.w[key][:37]
        self.assertEqual(self.real()["status"], "truncated")
        self.assertIsNone(self.real()["delay_ms"])

    def test_wheel_encoder_wrap_does_not_create_false_step(self):
        self.w["raw_target"][:, 1, 3] = 0  # Velocity-controlled wheel.
        self.change(1, "velocity", value=-.5)
        self.w["q"][:, 1] = np.pi-.00001
        self.w["q"][30:, 1] = -np.pi+.00001
        self.assertEqual(self.real()["status"], "no_response")

    def test_baseline_noise_rejects_jitter_but_resolves_position_step(self):
        self.change()
        self.w["q"][:, 0] = np.where(np.arange(len(self.w["q"])) % 2, .001, -.001)
        self.w["q"][36:, 0] += .02
        real = self.real()
        self.assertEqual(real["interval_ms"], [11, 13])
        self.assertEqual(real["channel"], "q")

    def test_first_effective_release_follows_inactive_axis_setpoint(self):
        self.w["raw_target"][:, 0, 3] = 0
        self.change(t=44)
        self.change(field="velocity", t=60, value=.6)
        self.feedback()
        inactive, row = self.report()["joints"]
        self.assertEqual(inactive["real"]["status"], "no_effective_change")
        self.assertEqual(row["command_ns"], BOARD+60*MS)
        self.assertEqual(row["real"]["interval_ms"], [11, 13])

    def test_independent_releases_in_one_grouped_action_each_have_a_delay(self):
        self.change()
        self.change(t=120, value=.5)
        self.w["dq"][36:41, 0] = .1
        self.feedback(t=131)
        first, second = self.report()["joints"]
        self.assertEqual([first["command_ns"], second["command_ns"]], [BOARD+60*MS, BOARD+120*MS])
        self.assertEqual(first["real"]["interval_ms"], [11,13])
        self.assertEqual(second["real"]["interval_ms"], [9,11])

    def test_simultaneous_fields_compose_one_effective_command(self):
        self.change()
        self.change(field="effort", value=-2.)
        self.feedback()
        row, = self.report()["joints"]
        self.assertEqual(row["command_ns"], BOARD+60*MS)
        self.assertEqual(row["real"]["status"], "no_effective_change")

    def test_position_crossing_started_before_release(self):
        self.change()
        self.w["q"][29:, 0] = .012  # First crossing at +59 ms, release at +60.
        self.assertEqual(self.real()["status"], "preexisting_motion")

    def test_group_tile_continuation_and_opposite_motion(self):
        self.change()
        self.event["changes"][0]["onset"] = False
        self.feedback()
        self.assertEqual(self.real()["status"], "ongoing_command")
        self.event["changes"][0]["onset"] = True
        self.feedback(dq=-.4)
        self.assertEqual(self.real()["status"], "opposite_motion")

    def test_raw_target_epoch_barrier_censors_archive_window(self):
        self.change()
        self.feedback()
        self.w["raw_target_epoch"] = (self.w["raw_target_send_ns"] >= BOARD+74*MS).astype(int)
        self.assertEqual(self.real()["status"], "quality_boundary")

    def test_reordered_sim_joints_and_independent_sampling(self):
        self.change()
        self.feedback()
        t = BOARD + np.arange(328, dtype=np.int64)*(MS//2)
        sim = dict(t_ns=t, q=np.zeros((len(t),2)), dq=np.zeros((len(t),2)),
                   joint_names=np.array(NAMES[::-1]))
        sim["dq"][136:, 1] = .05
        row, = self.report(sim)["joints"]
        self.assertEqual(row["sim"]["interval_ms"], [7, 9])
        self.assertEqual(row["sim"]["confirmation_ns"], BOARD + 73*MS)
        self.assertEqual(row["sim"]["baseline_samples"], row["real"]["baseline_samples"])
        self.assertEqual(row["real"]["interval_ms"], [11, 13])
        self.w["state_epoch"] = (self.w["send_ns"] >= BOARD + 71*MS).astype(int)
        self.assertEqual(self.report(sim)["joints"][0]["sim"]["status"], "quality_boundary")
        self.w.pop("state_epoch")
        cropped = dict(sim, t_ns=t[:140], q=sim["q"][:140], dq=sim["dq"][:140])
        self.assertIsNone(self.report(cropped)["joints"][0]["sim"]["delay_ms"])
        sim["t_ns"] = t-BOARD
        row, = self.report(sim)["joints"]
        self.assertIsNone(row["sim"]["delay_ms"])

    def test_repeated_board_clock_uses_feedback_from_same_host_epoch(self):
        self.change()
        self.feedback()
        old = self.w["dq"].copy()
        for key in ("send_ns", "q", "dq", "mono_ns"):
            tail = self.w[key].copy()
            if key == "mono_ns":
                tail += 3000*MS
            if key == "dq":
                tail[:] = 0
                tail[42:, 0] = .1  # New run crosses at +85 ms.
            self.w[key] = np.concatenate([self.w[key], tail])
        self.w["raw_target_mono_ns"] += 3000*MS
        self.event["changes"][0]["mono_ns"] += 3000*MS
        self.assertEqual(self.real()["interval_ms"], [23, 25])
        for key in ("send_ns", "q", "dq", "mono_ns"):
            self.w[key] = self.w[key][:len(old)]
        self.assertEqual(self.real()["status"], "quality_boundary")

    def test_incompatible_measured_directions_during_confirmation(self):
        self.change()
        self.w["q"][36:, 0] = .012
        self.w["dq"][37:, 0] = -.2
        self.assertEqual(self.real()["status"], "opposite_motion")

    def test_board_state_code_during_confirmation_blocks_estimate_only_on_affected_axis(self):
        self.change()
        self.feedback()
        self.w["state_num"] = np.full(self.w["q"].shape, 4096)
        self.w["state_num"][37, 1] = 0
        self.assertEqual(self.real()["status"], "estimated")
        self.w["state_num"][37, 0] = 0
        self.assertEqual(self.real()["status"], "quality_boundary")

    def test_quality_interruption_inside_baseline_is_distinct_from_short_recording(self):
        self.change()
        self.feedback()
        self.w["state_epoch"] = (self.w["send_ns"] >= BOARD+45*MS).astype(int)
        self.assertEqual(self.real()["status"], "quality_boundary")

    def test_named_fields_and_invalid_motor_feedback(self):
        self.change()
        self.feedback()
        state = np.stack((np.zeros_like(self.w["q"]), self.w["dq"], self.w["q"]), axis=2)
        self.w.update(state=state, state_fields=np.array(["err_num","velocity","position"]),
                      state_send_ns=self.w.pop("send_ns"), state_mono_ns=self.w.pop("mono_ns"),
                      target=self.w.pop("raw_target")[:, :, ::-1], target_fields=np.array(FIELDS[::-1]),
                      target_send_ns=self.w.pop("raw_target_send_ns"),
                      target_mono_ns=self.w.pop("raw_target_mono_ns"))
        self.w.pop("q")
        self.w.pop("dq")
        self.assertEqual(self.real()["interval_ms"], [11, 13])
        state[37, 0, 0] = 1
        self.assertEqual(self.real()["status"], "quality_boundary")


if __name__ == "__main__":
    unittest.main()
