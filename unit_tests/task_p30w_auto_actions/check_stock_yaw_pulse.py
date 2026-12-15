"""Offline check of the stock P30W yaw smoother against a sealed onboard debug trace."""
import argparse
import bisect
import gzip
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path


def run(debug_path, trial):
    release = json.loads((trial / "实机轮式截止判定_运行库复核.json").read_text())
    config = Path(release["试次配置原件"])
    if hashlib.sha256(config.read_bytes()).hexdigest() != release["配置SHA256"]:
        raise ValueError("配置摘要与已核对的实机配置不一致")
    rule = release["公式"]
    if rule["yaw_scale"] != 1.3 or rule["cutoff_value"] != 0.05 or rule["mode"] != "smoothed":
        raise ValueError("所选配置与本回放的速度缩放或退出判据不同")

    meta = json.loads((trial / "trial.json").read_text())
    result = meta["result"]
    rate = meta["schedule"]["slow_yaw_rad_s"]
    if rate != 0.13 or meta["schedule"]["fast_yaw_rad_s"] is not None:
        raise ValueError("需要单档 +0.13 rad/s 的已封口对照试次")
    start_ref = result["first_imu_board_ns"]
    with gzip.open(debug_path, "rt") as log:
        rows = [r for r in map(json.loads, log)
                if start_ref <= r.get("board_ns", 0) < start_ref + 6_000_000_000 and "yaw" in r]
    raw = [(r["board_ns"], r["yaw"]) for r in rows if r["source"] == "raw"]
    start = next(t for t, v in raw if math.isclose(v, rate * rule["yaw_scale"]))
    end = next(t for t, v in raw if t > start and abs(v) < 1e-8)
    hold_ticks = round((end - start) / 10_000_000)
    smooth = [(r["board_ns"], r["yaw"]) for r in rows if r["source"] == "smoothed"]
    times = [t for t, _ in smooth]
    if not all(b > a for a, b in zip(times, times[1:])):
        raise ValueError("速度样本板端时间逆序")

    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "pulse"
        ros_lib = "/opt/ros/humble/lib/x86_64-linux-gnu"
        subprocess.run(["c++", "-std=c++17", "-O2", "-I/opt/ros/humble/include",
                        str(Path(__file__).with_name("ruckig_yaw_step.cpp")),
                        "-L" + ros_lib, "-Wl,-rpath," + ros_lib, "-lruckig", "-o", str(exe)], check=True)

        def simulate(speed, ticks):
            data = subprocess.check_output([str(exe), str(speed), str(ticks)], text=True)
            return [float(row.split()[1]) for row in data.splitlines()]

        errors, sampling_offsets = [], []
        for i, model in enumerate(simulate(rate, hold_ticks)):
            mid = start + i * 10_000_000 + 5_000_000
            right = bisect.bisect_left(times, mid)
            if right == len(times) or not right:
                raise ValueError("调试记录未覆盖完整比较窗口")
            index = min((right - 1, right), key=lambda k: abs(times[k] - mid))
            sampling_offsets.append(abs(times[index] - mid))
            errors.append(abs(smooth[index][1] - model))

        pulses = []
        for ticks in (5, 8, 9, 10, 12, 15, 20, 30, 150):
            velocities = simulate(0.18, ticks)
            active = [i for i, v in enumerate(velocities) if v * v >= rule["cutoff_value"]]
            pulses.append(dict(input_ms=ticks * 10, peak_rad_s=max(velocities),
                               first_eligible_ms=active[0] * 10 if active else None,
                               eligible_end_exclusive_ms=(active[-1] + 1) * 10 if active else None))
    if max(sampling_offsets) > 3_000_000 or max(errors) >= 1e-5:
        raise ValueError("本机平滑模型未复现实录的上升和下降沿")
    return dict(physical_trial=str(trial), trial_id=meta["run_uuid"], debug_source=str(debug_path),
                sha256=hashlib.sha256(debug_path.read_bytes()).hexdigest(),
                reference_start_board_ns=start, reference_zero_board_ns=end,
                model="ROS Humble Ruckig velocity interface, dt 10 ms, yaw scale 1.3, a_max 10, j_max 30",
                reference_sdk_yaw_rad_s=rate, reference_hold_ms=hold_ticks * 10,
                compared_ticks=len(errors), max_abs_error_rad_s=max(errors),
                max_sample_offset_ms=max(sampling_offsets) / 1e6,
                cutoff=rule["cutoff_value"], modeled_sdk_yaw_rad_s=0.18, pulses=pulses,
                timing="Times label 10 ms control ticks from first raw nonzero tick. End exclusive.",
                scope="Model reproduces the recorded +0.13 waveform. +0.18 pulses predict eligibility "
                      "of the smoothed yaw only; wheel release, tire motion and physical stop require a trial.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("debug_frames", type=Path)
    parser.add_argument("reference_trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.debug_frames, args.reference_trial), indent=2, ensure_ascii=False))
