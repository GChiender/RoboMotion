"""Summarize sealed, signed P30W angle trials. Opens no robot connection."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import unicodedata

from auto_turn_replay import recheck_sealed_turn
from auto_turn_tail import measure_settled_tail
from auto_action_turn import SETTLED_ANGLE_PROFILES, recorded_turn_rates, turn_degrees, turn_profile, validate_settled_angle


def _trial(path):
    meta = json.loads(path.read_text())
    target = turn_degrees(meta["action"])
    if target is None:
        return None
    tolerance = turn_profile(target).tolerance_deg
    schedule = meta.get("schedule") or {}
    profile = schedule.get("control_profile", "standard")
    row = dict(
        trial=str(path.parent),
        device=meta["device"],
        urdf_sha256=meta["urdf_sha256"],
        run_uuid=meta["run_uuid"],
        capture_id=meta["capture_id"],
        target_yaw_deg=target,
        target_tolerance_deg=tolerance,
        control_profile=profile,
        execution_status=meta["execution_status"],
        measured_yaw_deg=None,
        error_deg=None,
        gyro_integral_deg=None,
        settling_window_yaw_span_deg=None,
        verified=False,
        hold_status="controller_unverified",
        settled_tail=dict(status="unavailable", reason="awaiting_export"),
        issues=[],
    )
    if profile not in ("standard", *SETTLED_ANGLE_PROFILES):
        row["issues"].append("unknown_control_profile")
    if profile in SETTLED_ANGLE_PROFILES:
        try:
            validate_settled_angle(target, schedule.get("requested_turn_rate_rad_s"), profile)
        except ValueError:
            row["issues"].append("invalid_settled_angle_schedule")
    result = meta.get("result") or {}
    if result.get("control_profile", "standard") != profile:
        row["issues"].append("control_profile_mismatch")
    try:
        row["yaw_rates_rad_s"] = list(recorded_turn_rates(target, meta.get("schedule")))
    except ValueError:
        row["yaw_rates_rad_s"] = []
        row["issues"].append("invalid_recorded_turn_schedule")
    if meta.get("reason"):
        row["issues"].append(meta["reason"])
    if (
        meta["target"]["relative_yaw_deg"] != target
        or meta["target"]["tolerance_deg"] != tolerance
    ):
        row["issues"].append("trial_target_mismatch")
    export_path = path.parent / "data/export.json"
    if not export_path.exists():
        row["issues"].append("awaiting_export")
        return row
    out = json.loads(export_path.read_text())
    if any(
        meta[key] != out[key]
        for key in ("name", "capture_id", "run_uuid", "execution_status")
    ):
        row["issues"].append("export_identity_mismatch")
        row["settled_tail"]["reason"] = "export_identity_mismatch"
        return row
    row["settled_tail"] = measure_settled_tail(path.parent, meta, target)
    out = recheck_sealed_turn(path.parent, meta, out, target)
    if row["execution_status"] != "finished" or out["status"] != "exported":
        row["issues"].append("trial_incomplete")
    else:
        stages = (out.get("sent", {}).get("move") or {}).get("stages", [])
        if [stage["target"][2] for stage in stages] != row["yaw_rates_rad_s"]:
            row["issues"].append("sent_rates_disagree_with_schedule")
    if (
        "turn_schedule_rates_rad_s" in out
        and out["turn_schedule_rates_rad_s"] != row["yaw_rates_rad_s"]
    ):
        row["issues"].append("export_schedule_mismatch")
    angle = out.get("turn_angle") or {}
    row["issues"].extend(angle.get("issues", []))
    if angle.get("status") != "verified":
        row["issues"].append("imu_replay_unverified")
    measured = angle.get("measured_yaw_deg")
    if (
        angle.get("target_yaw_deg") != target
        or angle.get("target_tolerance_deg") != tolerance
    ):
        row["issues"].append("replay_target_mismatch")
    elif type(measured) in (int, float) and math.isfinite(measured):
        row.update(
            measured_yaw_deg=measured,
            measured_yaw_basis="settled_imu_endpoint" if angle.get("status") == "verified" else "last_controller_imu",
            settling_peak_abs_gyro_rad_s=angle.get("settling_peak_abs_gyro_rad_s"),
            settling_sample_count=angle.get("settling_sample_count"),
            error_deg=measured - target,
            gyro_integral_deg=angle.get("gyro_integral_deg"),
            settling_window_yaw_span_deg=angle.get("settling_window_yaw_span_deg"),
        )
        if abs(measured - target) > tolerance + 1e-5:
            row["issues"].append("outside_tolerance")
    else:
        row["issues"].append("missing_measured_angle")
    row["issues"] = list(dict.fromkeys(row["issues"]))
    row["verified"] = not row["issues"]
    if row["verified"]:
        tail = row["settled_tail"]
        hold = tail.get("hold")
        if tail["status"] != "observed" or not hold:
            row["hold_status"] = "unavailable"
        elif hold["within_tolerance"] and tail["window"]["within_tolerance"]:
            row["hold_status"] = "held"
        else:
            row["hold_status"] = "outside_tolerance"
    return row


def _hold_summary(rows):
    """Include late misses in precision statistics so drift cannot disappear through selection."""
    statuses = Counter(r["hold_status"] for r in rows)
    measured = [r for r in rows if r["hold_status"] in ("held", "outside_tolerance")]
    errors = [r["settled_tail"]["error_deg"] for r in measured]
    return dict(held=statuses["held"], outside_tolerance=statuses["outside_tolerance"],
                controller_unverified=statuses["controller_unverified"], unavailable=statuses["unavailable"],
                capture_count=len({r["capture_id"] for r in measured}),
                mean_signed_error_deg=statistics.mean(errors) if errors else None,
                max_abs_error_deg=max(map(abs, errors), default=None),
                repeatability_stddev_deg=statistics.stdev(errors) if len(errors) > 1 else None)


def summarize(roots):
    paths = set()
    for root in roots:
        root = Path(root).resolve(strict=True)
        if (root / "trial.json").is_file():
            paths.add(root / "trial.json")
        else:
            base = root if root.name == "自动补录" else root / "自动补录"
            if not base.is_dir():
                raise ValueError(
                    f"找不到场次的自动补录目录或单次动作 trial.json：{root}"
                )
            paths.update(base.glob("*/trial.json"))
    trials = []
    seen = set()
    by_target = defaultdict(list)
    for path in sorted(paths):
        try:
            row = _trial(path)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"试次记录无法核验：{path} ({exc})") from exc
        if row is None:
            continue
        if not row["run_uuid"] or row["run_uuid"] in seen:
            raise ValueError(f"试次身份缺失或重复：{path}")
        seen.add(row["run_uuid"])
        trials.append(row)
        by_target[
            row["device"],
            row["urdf_sha256"],
            row["target_yaw_deg"],
            tuple(row["yaw_rates_rad_s"]),
            row["control_profile"],
        ].append(row)
    groups = []
    for (device, model, target, rates, profile), rows in sorted(by_target.items()):
        errors = [r["error_deg"] for r in rows if r["verified"]]
        observed = [r for r in rows if r["settled_tail"]["status"] == "observed"]
        tail_errors = [r["settled_tail"]["error_deg"] for r in observed]
        in_band = [r for r in observed if abs(r["settled_tail"]["error_deg"]) <= r["target_tolerance_deg"]]
        groups.append(
            dict(
                device=device,
                urdf_sha256=model,
                target_yaw_deg=target,
                yaw_rates_rad_s=list(rates),
                control_profile=profile,
                attempted=len(rows),
                verified=len(errors),
                hold=_hold_summary(rows),
                settled_tail=dict(
                    observed=len(observed),
                    unavailable=len(rows) - len(observed),
                    within_tolerance=len(in_band),
                    verified_and_within_tolerance=sum(r["verified"] for r in in_band),
                    mean_signed_error_deg=statistics.mean(tail_errors) if tail_errors else None,
                    max_abs_error_deg=max(map(abs, tail_errors), default=None),
                    repeatability_stddev_deg=statistics.stdev(tail_errors) if len(tail_errors) > 1 else None,
                ),
                mean_signed_error_deg=statistics.mean(errors) if errors else None,
                max_abs_error_deg=max(map(abs, errors), default=None),
                repeatability_stddev_deg=statistics.stdev(errors)
                if len(errors) > 1
                else None,
            )
        )
    return dict(groups=groups, trials=trials, source="sealed_export_imu_replay")


def _table(report):
    def degrees(value):
        return "—" if value is None else f"{value:+.3f}".replace("-", "−")

    def width(value):
        return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in value)

    rows = [["试次", "目标", "回零后 1 s", "回零后 3 s", "末窗中位", "末窗误差", "保持核验"]]
    verdicts = {"held": "通过", "outside_tolerance": "越界",
                "controller_unverified": "在线未通过", "unavailable": "保持数据不足"}
    for row in report["trials"]:
        tail = row["settled_tail"]
        decision = tail.get("sdk_decision") or {}
        at = {item["seconds"]: item["yaw_deg"] for item in decision.get("checkpoints", [])}
        verdict = verdicts[row["hold_status"]]
        if row["execution_status"] in ("aborted", "interrupted"):
            verdict = "中止"
        if tail.get("reason"):
            verdict += " / " + tail["reason"]
        rows.append([Path(row["trial"]).name, degrees(row["target_yaw_deg"]), degrees(at.get(1)),
                     degrees(at.get(3)), degrees(tail.get("measured_yaw_deg")), degrees(tail.get("error_deg")), verdict])
    widths = [max(map(width, column)) for column in zip(*rows)]
    lines = ["角度单位为度，左正右负。计时始于 SDK 决定回零所用的 IMU 帧。"]
    for row in rows:
        lines.append("  ".join(v + " " * (w-width(v)) for w, v in zip(widths, row)).rstrip())
    passed = sum(r["hold_status"] == "held" for r in report["trials"])
    lines.append(f"全程保持 {passed}/{len(report['trials'])} 次。要求在线核验通过，之后至五秒末窗结束均在容差内。")
    for group in report["groups"]:
        hold = group["hold"]
        if hold["repeatability_stddev_deg"] is None:
            continue
        n = hold["held"] + hold["outside_tolerance"]
        lines.append(f"{group['device']} {degrees(group['target_yaw_deg'])}° {group['control_profile']} "
                     f"{group['yaw_rates_rad_s']} rad/s，{hold['capture_count']} 场 {n} 次可复核，"
                     f"末窗误差标准差 {hold['repeatability_stddev_deg']:.3f}°，"
                     f"最大绝对误差 {hold['max_abs_error_deg']:.3f}°。")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="只读汇总转角重复性，保留中止试次，按设备、URDF、有符号目标、角速度和回零策略分组。"
    )
    parser.add_argument("paths", nargs="+", type=Path, metavar="场次或试次目录")
    parser.add_argument("--table", action="store_true", help="查看回零后 1 秒、3 秒、五秒末窗及逐帧保持结果")
    args = parser.parse_args()
    try:
        report = summarize(args.paths)
        print(_table(report) if args.table else json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
