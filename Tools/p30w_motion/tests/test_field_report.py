"""Operator evidence from scored windows, independent releases and full-session journals."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import JOINTS

try:
    from field_report import publish
except ModuleNotFoundError as exc:
    if exc.name != "field_report":
        raise
    publish = None


LEG = JOINTS[0]
STAMP = 1_790_000_000_000_000_123


def write_csv(path, rows, columns):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


def edge(event="001", stamp=STAMP, real=11, factory=14, calibrated=13, channel="dq", sim_channel="dq"):
    row = dict(
        session="run",
        split="holdout",
        event=event,
        joint=LEG,
        command_ns=stamp,
        command_mono_ns=stamp - STAMP + 199,
    )
    for key, value, chan in [
        ("real", real, channel),
        ("factory", factory, "dq"),
        ("calibrated", calibrated, sim_channel),
    ]:
        valid = isinstance(value, int)
        row.update(
            {
                f"{key}_status": "estimated" if valid else value,
                f"{key}_delay_ms": value if valid else None,
                f"{key}_lower_ms": value - 2 if valid else None,
                f"{key}_upper_ms": value if valid else None,
                f"{key}_channel": chan if valid else None,
            }
        )
    return row


def model(fitted):
    return dict(
        status="calibrated" if fitted else "factory_only",
        diagnostics={"by_joint": {}},
        training_sessions=["old"] if fitted else [],
        calibrated_joints=[LEG] if fitted else [],
        identified_factory_joints=[],
    )


def evaluation(path, rows, windows, fitted=True, status="compared", offset=0):
    path.mkdir(exist_ok=True)
    write_csv(path / "releases.csv", rows, edge().keys())
    joint_rows = [
        dict(
            joint=j,
            fit_status="fitted" if fitted and j == LEG else "insufficient_excitation",
            factory_q_rmse_rad=0.35,
            factory_dq_rmse_rad_s=0.81,
            calibrated_q_rmse_rad=(0.27 - offset if fitted else None),
            calibrated_dq_rmse_rad_s=(0.71 - offset if fitted else None),
        )
        for j in JOINTS
    ]
    write_csv(path / "per_joint.csv", joint_rows, joint_rows[0].keys())
    jsonl(path / "windows.jsonl", windows)
    report = dict(
        status=status,
        profile_status=model(fitted)["status"],
        holdout_sessions=["run"],
        window_counts={
            "windows": len(windows),
            "failed": int(status == "partial_failure"),
            "missing": int(status == "partial_failure"),
            "factory_scored": 1,
            "calibrated_scored": int(fitted),
        },
        source_kind="synthetic",
        device="mock",
    )
    (path / "report.json").write_text(json.dumps(report))


class FieldReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.src = self.root / "capture"
        (self.src / "command_events").mkdir(parents=True)
        (self.src / "command_events/gaps.jsonl").touch()
        self.source = SimpleNamespace(
            root=self.src,
            info=dict(id="run", analysis_status="complete", source_kind="synthetic", device="mock"),
        )
        self.window = dict(
            session="run",
            event="001",
            real_status="analyzed",
            factory_status="scored",
            calibrated_status="scored",
            unique_counts={"joint": 100, "imu": 10},
            t0_ns=1000,
            t1_ns=4000,
            start_mono_ns=150,
            end_mono_ns=215,
            gaps=[],
        )

    def run_report(self, old=True, new=True, sources=None):
        if publish:
            publish(self.out, sources or [self.source], model(old), None if new is None else model(new))
        self.assertTrue((self.out / "现场报告.md").is_file(), "missing operator report")

    def rows(self, name):
        with (self.out / name).open(encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))

    def test_exact_edge_integer_keys_and_common_denominator(self):
        rows = [
            edge(),
            edge(stamp=STAMP + 1, real=21, factory=31, calibrated=41),
            edge(stamp=STAMP + 2, real="preexisting_motion"),
        ]
        evaluation(self.out, rows, [self.window])
        fine = [
            edge(calibrated=10),
            edge(stamp=STAMP + 1, real=21, factory=31, calibrated=30, sim_channel="q"),
            edge(stamp=STAMP + 2, real="preexisting_motion"),
        ]
        evaluation(self.out / "refined", fine, [self.window], offset=0.1)
        self.run_report()
        all_axes = self.rows("现场逐轴.csv")
        self.assertEqual([r["joint"] for r in all_axes], JOINTS)
        axis = all_axes[0]
        self.assertEqual(
            [
                float(axis[k])
                for k in ("real_delay_median_ms", "real_lower_median_ms", "real_upper_median_ms")
            ],
            [16, 14, 16],
        )
        self.assertEqual(
            [
                float(axis[k])
                for k in ("factory_delay_median_ms", "legacy_delay_median_ms", "refined_delay_median_ms")
            ],
            [14, 13, 13],
        )
        self.assertEqual(int(axis["common_edges"]), 1)
        self.assertEqual(
            [float(axis[k + "_common_mae_ms"]) for k in ("factory", "legacy", "refined")], [3, 2, 1]
        )
        self.assertEqual(float(axis["factory_mae_ms"]), 6.5)
        self.assertAlmostEqual(float(axis["refined_q_rmse_rad"]), 0.17)
        self.assertEqual(axis["legacy_fit_status"], "fitted")
        self.assertEqual(axis["refined_fit_status"], "fitted")
        self.assertEqual(all_axes[1]["real_delay_median_ms"], "")
        edges = self.rows("现场边沿.csv")
        self.assertEqual([r["command_ns"] for r in edges], [str(STAMP + i) for i in range(3)])
        (unreadable,) = self.rows("不可测边沿.csv")
        self.assertEqual(unreadable["command_ns"], str(STAMP + 2))
        self.assertEqual(unreadable["exclusion"], "real/preexisting_motion")
        excluded = self.rows("未配对边沿.csv")
        self.assertEqual({r["command_ns"] for r in excluded}, {str(STAMP + 1), str(STAMP + 2)})
        self.assertIn("different_channel", str(excluded))
        self.assertIn("preexisting_motion", str(excluded))
        report = (self.out / "现场报告.md").read_text()
        self.assertIn("合成", report)
        self.assertIn("RR_foot_joint", report)

    def test_only_failed_traces_and_channel_mismatches_explain_exclusion(self):
        rows = [edge(real=24), edge(stamp=STAMP + 1, real=12, calibrated="no_response")]
        fine = [edge(real="truncated"), edge(stamp=STAMP + 1, real=12, sim_channel="q")]
        evaluation(self.out, rows, [self.window])
        evaluation(self.out / "refined", fine, [self.window])
        self.run_report()
        self.assertEqual(self.rows("不可测边沿.csv"), [])
        a, b = self.rows("未配对边沿.csv")
        self.assertEqual(a["exclusion"], "real_estimate_mismatch | refined_real/truncated")
        self.assertEqual(
            [a[t + "_status"] for t in ("real", "factory", "legacy", "refined")], ["estimated"] * 4
        )
        self.assertEqual(a["refined_real_status"], "truncated")
        self.assertEqual(a["real_delay_ms"], "24")
        self.assertEqual(b["exclusion"], "legacy/no_response | refined/different_channel")
        self.assertEqual(self.rows("现场逐轴.csv")[0]["common_edges"], "0")

    def test_disagreeing_raw_estimate_in_overlap_is_excluded_from_common_comparison(self):
        evaluation(self.out, [edge()], [self.window])
        evaluation(
            self.out / "refined",
            [edge(event="002", real=15, calibrated=15)],
            [dict(self.window, event="002")],
        )
        self.run_report()
        axis = self.rows("现场逐轴.csv")[0]
        self.assertEqual(axis["common_edges"], "0")
        self.assertEqual(axis["refined_common_mae_ms"], "")
        self.assertEqual(self.rows("不可测边沿.csv"), [])
        (row,) = self.rows("未配对边沿.csv")
        self.assertIn("real_estimate_mismatch", str(row))
        self.assertEqual(row["legacy_event"], "001")
        self.assertEqual(row["refined_event"], "002")
        self.assertIn("轨迹评分覆盖不同", (self.out / "现场报告.md").read_text())

    def test_first_session_factory_baseline_v1_only_and_window_reasons(self):
        missing = dict(
            self.window,
            event="002",
            reason="missing_window",
            real_status="missing_window",
            factory_status="missing_window",
            calibrated_status="unfitted",
            gaps=[dict(kind="stream_missing", stream="imu")],
            unique_counts={"joint": 0, "imu": 0},
        )
        evaluation(
            self.out,
            [
                edge(calibrated="unfitted"),
                edge("002", STAMP + 1, "missing_window", "missing_window", "unfitted"),
            ],
            [self.window, missing],
            fitted=False,
            status="partial_failure",
        )
        self.run_report(False, None)
        axis = self.rows("现场逐轴.csv")[0]
        self.assertEqual((axis["factory_pairs"], float(axis["factory_mae_ms"])), ("1", 3))
        self.assertEqual(axis["legacy_common_mae_ms"], "")
        self.assertEqual(axis["refined_delay_median_ms"], "")
        records = self.rows("不可测边沿.csv")
        self.assertIn("missing_window", str(records))
        self.assertIn("imu", str(records))
        report = (self.out / "现场报告.md").read_text()
        self.assertIn("部分", report)
        self.assertIn("原厂", report)

    def test_full_session_evidence_includes_uncovered_gap_and_verified_zero_capture(self):
        evaluation(self.out, [], [self.window], fitted=False)
        jsonl(
            self.src / "command_events/gaps.jsonl",
            [
                dict(kind="host_receive_gap", stream="state", start_mono_ns=11, end_mono_ns=41),
                dict(kind="unchanged_imu_values_candidate", stream="imu", start_mono_ns=151, end_mono_ns=161),
            ],
        )
        empty = self.root / "empty"
        empty.mkdir()
        (empty / "capture.json").write_text(
            json.dumps(
                dict(
                    state="incomplete",
                    start_mono_ns=28,
                    stop_mono_ns=99,
                    frames={"latentos/imu": 0},
                    reason="requested",
                )
            )
        )
        jsonl(
            empty / "events.jsonl",
            [
                dict(event="transport_down", host_mono_ns=30, reason="session_closed"),
                dict(
                    event="topic_silent",
                    host_mono_ns=70,
                    topic="latentos/imu",
                    gap_start_mono_ns=29,
                    had_sample=False,
                ),
            ],
        )
        with (empty / "events.jsonl").open("a") as file:
            file.write('{"event":')  # Abrupt end in a capture-side diagnostic log.
        archived = self.root / "selected"
        archived.mkdir()
        sources = [
            self.source,
            SimpleNamespace(root=empty, info=dict(id="zero", analysis_status="no_packets")),
            SimpleNamespace(root=archived, info=dict(id="archive", analysis_status="historical_reference")),
        ]
        self.run_report(False, None, sources=sources)
        evidence = [json.loads(line) for line in (self.out / "断流.jsonl").read_text().splitlines()]
        indexed = {r["kind"]: r for r in evidence}
        outside = indexed["host_receive_gap"]
        self.assertEqual(
            (outside["session"], outside["overlap_windows"], outside["start_mono_ns"]), ("run", 0, 11)
        )
        self.assertEqual(outside["source"], "command_events/gaps.jsonl")
        self.assertEqual(indexed["unchanged_imu_values_candidate"]["category"], "quality_note")
        self.assertEqual(indexed["transport_down"]["reason"], "session_closed")
        self.assertEqual(indexed["no_packets"]["frames"], {"latentos/imu": 0})
        self.assertFalse(indexed["topic_silent"]["had_sample"])
        self.assertEqual(indexed["unreadable_evidence"]["source"], "events.jsonl")
        self.assertEqual(indexed["archive_without_gap_journal"]["session"], "archive")
        self.assertNotIn("power_off", str(evidence))

    def test_missing_edge_in_one_evaluation_remains_in_coverage(self):
        evaluation(self.out, [], [self.window])
        evaluation(self.out / "refined", [edge()], [self.window])
        self.run_report()
        axis = self.rows("现场逐轴.csv")[0]
        self.assertEqual((axis["edge_count"], axis["real_estimated"], axis["common_edges"]), ("1", "1", "0"))
        self.assertIn("missing_edge", str(self.rows("未配对边沿.csv")))

    def test_gap_coverage_counts_distinct_windows_with_equal_bounds_once_per_evaluation(self):
        windows = [self.window, dict(self.window, event="002")]
        evaluation(self.out, [], windows)
        evaluation(self.out / "refined", [], windows)
        jsonl(
            self.src / "command_events/gaps.jsonl",
            [dict(kind="transport_outage", stream=None, start_mono_ns=199, end_mono_ns=234)],
        )
        self.run_report()
        (entry,) = list(map(json.loads, (self.out / "断流.jsonl").read_text().splitlines()))
        self.assertEqual(entry["overlap_windows"], 2)

    def test_duplicate_within_evaluation_is_rejected(self):
        evaluation(self.out, [edge(), edge(event="002")], [self.window])
        self.assertIsNotNone(publish, "missing operator publisher")
        with self.assertRaisesRegex(ValueError, "重复"):
            publish(self.out, [self.source], model(True), None)


if __name__ == "__main__":
    unittest.main()
