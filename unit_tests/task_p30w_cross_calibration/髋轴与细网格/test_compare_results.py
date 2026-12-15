"""Independent edge pairing and cross-cohort report invariants."""
import unittest

from compare_results import MODES, check_frozen, compare_edges, timing

JOINT = "RR_hip_joint"
SESSION = "synthetic-holdout"


def release(board, host, predicted, *, channel="dq", actual=28):
    return dict(session=SESSION, split="holdout", joint=JOINT,
                command_ns=str(board), command_mono_ns=str(host),
                real_status="estimated", real_delay_ms=str(actual),
                real_channel="dq", real_lower_ms=str(actual - 2), real_upper_ms=str(actual),
                calibrated_status="estimated", calibrated_delay_ms=str(predicted),
                calibrated_channel=channel, calibrated_lower_ms=str(predicted - 2),
                calibrated_upper_ms=str(predicted))


class ReportComparison(unittest.TestCase):
    def setUp(self):
        self.rows = {m: [release(100, 101, pred), release(200, 201, pred)]
                     for m, pred in zip(MODES, [2, 26, 28])}
        self.phases = {(JOINT, 100): "on", (JOINT, 200): "off"}

    def counts(self):
        return timing(compare_edges(self.rows, self.phases, SESSION))

    def test_maes_use_identical_keys_and_channels(self):
        self.rows["fine"][1] = release(200, 201, 200, channel="q")
        self.rows["baseline"][1] = release(200, 201, 200)
        data = self.counts()
        self.assertEqual(data["common_pairs"], 1)
        self.assertEqual([data[m + "_mae_ms"] for m in MODES], [26, 2, 0])
        self.assertEqual([data[m + "_same_channel"] for m in MODES], [2, 2, 1])
        self.assertEqual(data["noncomparable"], 1)

    def test_monotonic_stamp_distinguishes_otherwise_equal_edges(self):
        self.rows["fine"][0]["command_mono_ns"] = "999"
        counts = self.counts()
        self.assertEqual(counts["common_pairs"], 1)
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["missing_model_row"], 2)

    def test_scheduled_edges_missing_from_every_model_remain_visible(self):
        self.rows = {m: [] for m in MODES}
        data = self.counts()
        self.assertEqual(data["total"], 2)
        self.assertEqual(data["noncomparable"], 2)
        self.assertIsNone(data["baseline_mae_ms"])
        self.assertIsNone(data["real_observed_median_ms"])

    def test_disagreeing_feedback_is_rejected_even_when_model_channels_differ(self):
        self.rows["fine"][0] = release(100, 101, 20, channel="q", actual=30)
        with self.assertRaisesRegex(ValueError, "反馈"):
            self.counts()

    def test_repeated_keys_are_rejected(self):
        self.rows["fine"].append(self.rows["fine"][0])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.counts()

    def test_frozen_profile_content_must_match_even_if_claimed_id_matches(self):
        first = {"parameters": {"delay_ms": 28}, "profile_sha256": "same"}
        second = {"parameters": {"delay_ms": 29}, "profile_sha256": "same"}
        with self.assertRaisesRegex(ValueError, "冻结"):
            check_frozen(first, second)
