"""Check production calibration, frozen replay and recorder evidence against independent references."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "task_p30w_cross_calibration/髋轴与细网格"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def verify():
    training = HERE / "全轴独立复验"
    replay = HERE / "全轴冻结复算"
    truth = read(REFERENCE / "新动作/truth.json")["changed_axes"]
    fields = ("现场报告.md", "现场逐轴.csv", "现场边沿.csv", "不可测边沿.csv", "未配对边沿.csv", "断流.jsonl", "profiles.json")
    for filename in fields:
        assert (training / filename).read_bytes() == (replay / filename).read_bytes(), filename
    for mode, subdir in (("baseline", ""), ("fine", "refined")):
        reference = REFERENCE / "results/new" / mode
        for name in ("per_joint.csv", "windows.jsonl", "releases.csv"):
            assert (training / subdir / name).read_bytes() == (reference / name).read_bytes(), (mode, name)
        report = read(training / subdir / "report.json")
        expected = read(reference / "report.json")
        assert report["window_counts"] == expected["window_counts"]
        assert report["factory"] == expected["factory"] and report["calibrated"] == expected["calibrated"]
        assert report["window_counts"]["calibrated_scored"] == 64 and report["window_counts"]["failed"] == 0
    bundle = read(training / "profiles.json")
    params = bundle["refined"]["parameters"]
    assert len(truth) == 16 and set(truth) == set(params)
    assert all(values["delay_ms"] == truth[name]["delay_ms"] for name, values in params.items())
    assert all(values["extra_damping_nm_s_rad"] == 0 for name, values in params.items() if name.endswith("_hip_joint"))
    assert bundle["legacy"] == read(REFERENCE / "results/new/baseline/profile.json")
    assert len(table(training / "现场逐轴.csv")) == 16
    rows = table(training / "现场边沿.csv")
    common = [r for r in rows if r["common"] == "1"]
    excluded = table(training / "未配对边沿.csv")
    unmeasurable = table(training / "不可测边沿.csv")
    assert excluded == [r for r in rows if r["common"] == "0"]
    assert unmeasurable == [r for r in rows if r["real_status"] != "estimated"]
    assert (len(rows), len(common), len(unmeasurable), len(excluded)) == (64, 47, 15, 17)
    mae = {m: mean(abs(float(r[m + "_minus_real_ms"])) for r in common) for m in ("factory", "legacy", "refined")}
    assert mae["refined"] == 0 and mae["legacy"] < mae["factory"]
    historical = HERE / "实机历史复核"
    assert table(historical / "现场边沿.csv") == []
    history = table(historical / "现场逐轴.csv")
    assert len(history) == 16 and all(r["factory_q_rmse_rad"] and not r["real_delay_median_ms"] for r in history)
    local = read(HERE / "回环最终验收/result.json")
    assert float(local["clean"]["real_delay_ms"]) == 24 and local["broken"]["real_delay_ms"] == ""
    assert local["empty"] == {"exit": 2, "rows": 16, "status": "no_packets"}
    paired = read(HERE / "verified_pair_loopback/installed-final/result.json")
    program = HERE.parents[1] / "Tools/p30w_motion"
    assert paired["field_report_sha256"] == hashlib.sha256((program / "field_report.py").read_bytes()).hexdigest()
    assert paired["entry"] == str(program / "motion")
    assert all(r["common"] == "1" for r in paired["observed"]) and len(paired["observed"]) == 2
    for filename, digest in read(HERE / "deployed.json").items():
        assert hashlib.sha256((program / filename).read_bytes()).hexdigest() == digest, filename
    return dict(
        independent_input_delays_matched=16, joints=16, total=len(rows), measured=len(rows)-len(unmeasurable),
        all_models_common=len(common), missing_measured=len(unmeasurable), unpaired=len(excluded),
        delay_mae_ms=mae, heldout_real_history_release_count=0,
        trained_capture_replay_ms=paired["observed"],
        loopback_clean_gap_zero=local,
        identical_reference_files_per_algorithm=["per_joint.csv", "windows.jsonl", "releases.csv"],
        frozen_replay_identical_fields=fields,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
