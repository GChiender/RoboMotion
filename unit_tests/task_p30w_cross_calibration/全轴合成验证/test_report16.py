"""Reproduce the coverage check on either the historical or new held-out release file."""
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
AXES = {f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR")
        for part in ("hip", "thigh", "calf", "foot")}


class EvidenceTests(unittest.TestCase):
    def test_heldout_release_evidence_has_sixteen_named_axes(self):
        run = Path(os.environ.get("REPORT16_RUN", HERE / "验证"))
        with (run / "releases.csv").open() as stream:
            driven = {r["joint"] for r in csv.DictReader(stream)}
        self.assertEqual(driven, AXES)

    def test_old_two_axis_truth_is_rejected_even_with_nominal_sixteen_table_rows(self):
        from report16 import check_axes, read_json
        legacy = HERE.parent / "合成动作验证" / "per_joint.csv"
        with legacy.open() as stream:
            check_axes([r["joint"] for r in csv.DictReader(stream)], "per_joint")
        with self.assertRaisesRegex(ValueError, "FL_hip_joint"):
            check_axes(read_json(HERE.parent / "fixtures/truth.json")["changed_axes"], "truth")

    def test_three_trace_pair_requires_same_channel_and_complete_response(self):
        from report16 import pair_statistics
        def release(real, factory, calibrated):
            out = {}
            for key, observation in zip(("real", "factory", "calibrated"), (real, factory, calibrated)):
                out[key + "_status"] = "estimated" if observation else "opposite_motion"
                out[key + "_delay_ms"] = str(observation[0]) if observation else ""
                out[key + "_channel"] = observation[1] if observation else ""
            return out
        ok = [release((10, "dq"), (2, "dq"), (12, "dq")), release((6, "q"), (4, "q"), (6, "q"))]
        excluded = [release((6, "q"), (2, "dq"), (6, "q")), release(None, (0, "q"), (0, "q"))]
        self.assertEqual(pair_statistics(ok + excluded), (2, 5.0, 1.0))
        self.assertEqual(pair_statistics(excluded), (0, None, None))
        self.assertEqual(pair_statistics([]), (0, None, None))

    def test_no_eligible_holds_out_both_model_maes_and_keeps_all_axes(self):
        from report16 import write
        run = Path(os.environ.get("REPORT16_RUN", HERE / "验证"))
        source = Path(os.environ.get("REPORT16_ROOT", run.parent))
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            (case / "fixtures").mkdir()
            shutil.copyfile(source / "fixtures/truth.json", case / "fixtures/truth.json")
            for name in ("验证", "冻结复算"):
                folder = case / name
                folder.mkdir()
                for filename in ("profile.json", "split.json", "report.json"):
                    shutil.copyfile(source / name / filename, folder / filename)
                for filename in ("releases.csv", "per_joint.csv"):
                    with (source / name / filename).open() as stream:
                        reader = csv.DictReader(stream)
                        fields = reader.fieldnames
                        records = list(reader)
                    for row in records:
                        if filename == "releases.csv":
                            row.update(real_status="opposite_motion", real_channel="", real_delay_ms="",
                                       real_lower_ms="", real_upper_ms="")
                            for model in ("factory", "calibrated"):
                                row[model + "_comparison"] = "unmeasurable"
                                row[model + "_minus_real_ms"] = ""
                        else:
                            n = int(row["release_count"])
                            row.update(real_estimated=0, real_unmeasurable=n,
                                       real_status_counts=json.dumps({"opposite_motion": n}),
                                       real_delay_median_ms="", real_lower_median_ms="", real_upper_median_ms="",
                                       paired_release_count=0)
                            for model in ("factory", "calibrated"):
                                row[model + "_paired_delay_mae_ms"] = ""
                                row[model + "_same_channel_pairs"] = 0
                                row[model + "_delay_mae_ms"] = ""
                    with (folder / filename).open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fields)
                        writer.writeheader()
                        writer.writerows(records)
            write(case)
            with (case / "逐轴验证.csv").open() as stream:
                output = list(csv.DictReader(stream))
            self.assertEqual({r["joint"] for r in output}, AXES)
            self.assertEqual(len(output), 16)
            for r in output:
                self.assertEqual(r["paired_release_count"], "0")
                self.assertEqual(r["factory_paired_delay_mae_ms"], "")
                self.assertEqual(r["calibrated_paired_delay_mae_ms"], "")
            self.assertIn("无可比边沿", (case / "逐轴验证.md").read_text())

    def test_missing_or_duplicate_axis_report_rows_rejected(self):
        from report16 import check_axes
        ordered = sorted(AXES)
        for damaged in (ordered[1:], ordered + ordered[:1]):
            with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                check_axes(damaged, "per_joint")


if __name__ == "__main__":
    unittest.main()
