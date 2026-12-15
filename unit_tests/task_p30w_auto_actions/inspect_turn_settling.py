"""Use the first arbitrated zero on the robot clock to compare actual settling trajectories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from replay_two_turns import load_trace
from auto_action_sdk import decode_imu_heading
from auto_action_turn import settling_limits


def fault_trace(trial):
    review = json.loads((trial / "独立复核_停稳窗.json").read_text())
    meta = json.loads((trial / "trial.json").read_text())
    if (review["run_uuid"] != meta["run_uuid"] or review["strict_official_tail_result"]["status"] != "unavailable"
            or review["zero_arbiter"]["nonzero_after_first_until_tail_end"] != 0):
        raise ValueError("004 回零与归档身份不符")
    scope = review["raw_scope"]
    primary = review["recorders"]["定向遥测实录"]
    stop = review["zero_arbiter"]["first_arb_zero_board_ns"]
    tail_end = scope["shared_window_end_board_ns"]
    samples = []
    for name in primary["native_files"]:
        path = trial.parents[1] / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != review["source_sha256"][name]:
            raise ValueError(f"004 分片校验失败 {name}")
        with gzip.open(path, "rt") as stream:
            for line in stream:
                _, _, topic, wire = json.loads(line)
                if topic == "latentos/imu":
                    sample = decode_imu_heading(bytes.fromhex(wire))
                    if stop - 550_000_000 <= sample[0] <= tail_end:
                        samples.append(sample)
    ref = scope["reference_yaw_rad"]
    terminal = primary["fixed_tail"]["yaw_median_deg"]
    tail_start = scope["shared_window_start_board_ns"]
    bs, ys, gs = zip(*samples)
    return (bs, ys, gs, ref, stop, tail_start, terminal, meta["result"]["gyro_bias_rad_s"],
            None, meta["run_uuid"])


def observe(trial, target, *, fault=False):
    if fault:
        bs, ys, gs, ref, zero, tail_start, terminal, bias, sdk, uuid = fault_trace(trial)
    else:
        trace, tail = load_trace(trial, target)
        bs, ys, gs, ref = trace.ts, trace.yaws, trace.gyros, trace.ref_yaw
        zero, tail_start = tail["zero_echo_board_ns"], tail["window"]["start_board_ns"]
        terminal, bias, sdk, uuid = tail["measured_yaw_deg"], tail["gyro_bias_rad_s"], tail["sdk_decision"], trace.uuid
    direction = math.copysign(1, target)
    # Subtract robot timestamps as integers before converting to ms.
    stamps = np.asarray(bs, dtype=np.int64)
    t = (stamps - zero) / 1e6
    yaw = np.array([direction * math.degrees(math.remainder(y - ref, math.tau)) for y in ys])
    rate = np.degrees(np.asarray(gs) - bias) * direction
    terminal *= direction
    if t[0] > -100 or t[-1] < 2000 or max(np.diff(t[t >= -110])) > 10 or min(np.diff(t)) <= 0:
        raise ValueError(f"回零附近原始 IMU 不连续 {trial.name}")
    tail_mask = stamps >= tail_start
    if not np.isclose(np.median(yaw[tail_mask]), terminal, atol=1e-4, rtol=0):
        raise ValueError("原包与独立末窗角度不符")
    zero_yaw = float(np.interp(0., t, yaw))
    after = np.searchsorted(t, 0.)
    before = after if t[after] == 0 else after - 1
    bracket = dict(before_progress_deg=float(yaw[before]), before_ms=float(t[before]),
                   after_progress_deg=float(yaw[after]), after_ms=float(t[after]))
    post = np.flatnonzero(t >= 0)
    peak = post[yaw[post].argmax()]
    peak_yaw = max(zero_yaw, float(yaw[peak]))
    peak_ms = float(t[peak]) if peak_yaw > zero_yaw else 0.
    by_ms = {str(ms): float(np.interp(ms, t, yaw)) for ms in (0, 100, 200, 500, 1000, 2000)}

    span_limit, gyro_limit = settling_limits(1.)
    first_still = None
    for i in np.flatnonzero(t >= 500.):
        start = t[i] - 500.
        first = np.searchsorted(t, start)
        headings = yaw[first:i+1]
        boundary = np.interp(start, t, yaw)
        if max(boundary, max(headings)) - min(boundary, min(headings)) > span_limit:
            continue
        rates = rate[first:i+1]
        if max(abs(np.interp(start, t, rate)), max(abs(rates))) > math.degrees(gyro_limit):
            continue
        first_still = dict(board_ns=int(stamps[i]), ms_after_board_zero=float(t[i]),
                           endpoint_progress_deg=float(yaw[i]),
                           endpoint_minus_late_median_deg=float(yaw[i]-terminal),
                           max_later_deviation_from_endpoint_deg=float(max(abs(yaw[i:] - yaw[i]))))
        break
    if first_still is None:
        raise ValueError("没有满足原始静稳窗的样本")
    from_zero = zero_yaw - terminal
    rise = peak_yaw - zero_yaw
    rebound = peak_yaw - terminal
    if not math.isclose(rebound - rise, from_zero, abs_tol=1e-9):
        raise ArithmeticError("角度分段不闭合")
    sdk_progress = direction * sdk["yaw_deg"] if sdk else None
    row = dict(trial=trial.name, uuid=uuid, signed_target_deg=target, release_board_zero_ns=zero,
               release_kind="telemetry_fault" if fault else "angle_decision", sdk_decision_progress_deg=sdk_progress,
               native_samples_bracketing_zero=bracket, board_zero_progress_deg=zero_yaw,
               peak_progress_deg=peak_yaw, peak_after_zero_ms=peak_ms,
               late_median_progress_deg=terminal, delta_board_zero_to_peak_deg=rise,
               recoil_peak_to_tail_deg=rebound, loss_board_zero_to_tail_deg=from_zero,
               progress_at_ms_after_zero=by_ms, first_post_zero_quiet_half_second=first_still)
    return row, (t, yaw - zero_yaw, rate)


def brake_replay(session, rows, waves, plt, out):
    """Compare only post-zero yaw increments; absolute URDF discrepancy is also retained."""
    directory = session/"离线仿真/右转60度_001标定_002留出_机身"
    ground = json.loads((directory/"body_ground.json").read_text())
    t_grid = np.arange(0., 1000.1, 5.)
    comparisons = []

    def score(relative_yaw, final_increment, real_yaw, real_final):
        errors = relative_yaw - real_yaw
        return dict(relative_yaw_rmse_first_s_deg=float(np.sqrt(np.mean(errors**2))),
                    max_abs_relative_yaw_error_first_s_deg=float(max(abs(errors))),
                    predicted_late_increment_deg=float(final_increment),
                    measured_late_increment_deg=float(real_final),
                    late_increment_error_deg=float(final_increment-real_final))

    for i, (row, (t, y, rate)) in enumerate(zip(rows, waves)):
        if row["signed_target_deg"] > 0 and row["release_kind"] == "angle_decision":
            continue
        observed = np.interp(t_grid, t, y)
        measured_final = -row["loss_board_zero_to_tail_deg"]
        # Apply a measured displacement from the other right turn, or the arithmetic
        # average of two left turns to the early fault. Do not fit time or amplitude.
        donors = [j for j, other in enumerate(rows) if other["signed_target_deg"] == row["signed_target_deg"]
                  and other["release_kind"] == "angle_decision" and j != i]
        estimated = np.mean([np.interp(t_grid, waves[j][0], waves[j][1]) for j in donors], axis=0)
        tail = np.mean([-rows[j]["loss_board_zero_to_tail_deg"] for j in donors])
        report = dict(trial=row["trial"], uuid=row["uuid"], donor_uuids=[rows[j]["uuid"] for j in donors],
                      empirical=score(estimated, tail, observed, measured_final))
        if row["signed_target_deg"] < 0:
            number = row["trial"][-3:]
            archived = directory/number/"imu_curves.npz"
            spec = ground["trials"][number]
            if spec["run_uuid"] != row["uuid"] or hashlib.sha256(archived.read_bytes()).hexdigest() != spec["curves_sha256"]:
                raise ValueError(f"URDF 回放身份不符 {number}")
            report["urdf_sha256_of_curves"] = spec["curves_sha256"]
            with np.load(archived, allow_pickle=False) as data:
                sim_t = (data["board_ns"] - row["release_board_zero_ns"])/1e6
                real = -data["real_yaw_deg"]
                if (not np.allclose(np.interp(t_grid, sim_t, real) - np.interp(0., sim_t, real), observed, atol=1e-4, rtol=0)
                        or sim_t[0] >= 0 or sim_t[-1] < 1000):
                    raise ValueError("URDF 与实机曲线的板时或坐标不符")
                overlays = [("实机 IMU", observed, measured_final, "#222222"),
                            ("移植另一次右转的回摆", estimated, tail, "#3279a3")]
                for prefix in ("baseline", "calibrated"):
                    sim_y = -data[prefix+"_yaw_deg"]
                    sim_zero = float(np.interp(0., sim_t, sim_y))
                    sim_end = float(np.median(sim_y[-spec["tail_samples"]:]))
                    series = np.interp(t_grid, sim_t, sim_y) - sim_zero
                    metrics = score(series, sim_end-sim_zero, observed, measured_final)
                    metrics["simulated_absolute_board_zero_progress_deg"] = sim_zero
                    metrics["simulated_absolute_late_progress_deg"] = sim_end
                    report["urdf_"+prefix] = metrics
                    name, color = ("原厂 URDF", "#9c6034") if prefix == "baseline" else ("调整轮地摩擦的 URDF", "#9570a6")
                    overlays.append((name, series, sim_end-sim_zero, color))
                if number == "002":
                    fig, (ax, late) = plt.subplots(1, 2, sharey=True, figsize=(9, 4.2),
                        gridspec_kw={"width_ratios": (7, 1)}, constrained_layout=True)
                    for idx, (label, curve, final, color) in enumerate(overlays):
                        ax.plot(t_grid, curve, color=color, lw=2, label=label)
                        late.scatter(idx, final, color=color, s=32)
                    ax.set_title("留出右转 002 · 板端回零后的航向变化")
                    ax.set_xlabel("板端仲裁首次回零后（ms）")
                    ax.set_ylabel("相对回零时的转角（°），向右为正")
                    ax.legend(fontsize=9)
                    late.set_title("停稳末窗")
                    late.set_xticks([])
                    late.set_xlim(-.6, 3.6)
                    for axis in (ax, late):
                        axis.axhline(0., color="0.6", lw=.8)
                        axis.grid(alpha=.15)
                    fig.savefig(out/"right002_brake_replay.png", dpi=160)
                    plt.close(fig)
        comparisons.append(report)
    return comparisons


def run(session, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["WenQuanYi Micro Hei", "Noto Sans CJK JP", "DejaVu Sans"]
    out.mkdir(parents=True, exist_ok=True)
    trials = [("原地左转60度_002", 60), ("原地左转60度_003", 60),
              ("原地右转60度_001", -60), ("原地右转60度_002", -60), ("原地左转60度_004", 60)]
    rows, waves = [], []
    for name, target in trials:
        row, curve = observe(session / "自动补录" / name, target, fault=name.endswith("004"))
        rows.append(row)
        waves.append(curve)
    # Same clock and same physical event for the two references and the held-out abort.
    a, b, *_, held = rows
    losses = [r["loss_board_zero_to_tail_deg"] for r in (a, b)]
    mean_loss = sum(losses)/len(losses)
    predicted = held["board_zero_progress_deg"] - mean_loss
    heldout = dict(training_uuids=[a["uuid"], b["uuid"]], tested_uuid=held["uuid"],
                   input_anchor="interpolated native IMU at the first board arbiter move-to-zero edge",
                   calibration_loss_deg=losses, test_loss_deg=held["loss_board_zero_to_tail_deg"],
                   predicted_tail_deg=predicted, observed_tail_deg=held["late_median_progress_deg"],
                   prediction_minus_observed_deg=predicted-held["late_median_progress_deg"],
                   predicted_interval_from_two_losses_deg=sorted(held["board_zero_progress_deg"] - l for l in losses))
    sample_sensitivity = {}
    for key in ("before_progress_deg", "after_progress_deg"):
        losses_here = [r["native_samples_bracketing_zero"][key] - r["late_median_progress_deg"] for r in (a, b)]
        estimate = held["native_samples_bracketing_zero"][key] - sum(losses_here)/2
        sample_sensitivity[key] = estimate - held["late_median_progress_deg"]
    heldout["prediction_minus_observed_using_adjacent_native_samples_deg"] = sample_sensitivity
    payload = dict(clock="board, first raw arbitrated zero edge is t=0",
                   angle="positive in the commanded direction; raw quaternion relative to the trial baseline",
                   late_reference="native IMU median in final 0.5 s ending approximately 5 s after trial closure",
                   trials=rows, independent_aborted_left_stop=heldout,
                   post_zero_response_comparisons=brake_replay(session, rows, waves, plt, out))
    (out/"stop_windows.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8.5, 5.8), constrained_layout=True)
    for row, (t, yaw, rate), color in zip(rows, waves, ["#285a88", "#4e9383", "#a34926", "#a78228", "#6d5887"]):
        label = ("左" if row["signed_target_deg"]>0 else "右") + row["trial"][-3:]
        abort = label == "左004"
        line = "--" if abort else "-"
        cut = (t >= -105) & (t <= 1505)
        axs[0].plot(t[cut], yaw[cut], line, color=color, label=label + ("（中止）" if abort else ""))
        axs[1].plot(t[cut], rate[cut], line, color=color, alpha=.9)
        still = row["first_post_zero_quiet_half_second"]
        axs[0].plot(still["ms_after_board_zero"], still["endpoint_progress_deg"]-row["board_zero_progress_deg"],
                    marker="o", color=color, ms=4)
    axs[0].set_title("P30W 实机回零后的回摆（沿原转向为正）")
    axs[0].set_ylabel("相对回零时的转角（°）")
    axs[1].set_ylabel("去偏机身 Z 轴角速度（°/s）")
    axs[1].set_xlabel("板端仲裁首次回零后（ms）")
    axs[0].plot([], [], "ko", ms=4, label="首次达到 0.5 秒静稳")
    axs[0].legend(ncol=3, fontsize=8)
    for ax in axs:
        ax.axvline(0, color="0.48", lw=.8)
        ax.axhline(0, color="0.65", lw=.6)
        ax.grid(alpha=.13)
        ax.set_xlim(-100, 1500)
    fig.savefig(out/"stop_windows.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.session, args.out)
