"""Independent, native-clock P30W calibration evaluation, grouped by held-out capture."""

import bisect
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from dynamics import IneligibleWindow
from dynamics_score import score
from joint_response import CONTROL, estimate_response
from replay import JOINTS

MODELS = ("factory", "calibrated")
TRACES = ("real", *MODELS)
METRICS = ("q_rmse_rad", "dq_rmse_rad_s", "tau_rmse_reported_vs_model_nm")
ERRORS = (ValueError, RuntimeError, KeyError, IndexError, OSError, TypeError)


def declarations(event):
    released = set()
    for c in event["changes"]:
        if c["field"] in CONTROL:
            receipt = int(c["mono_ns"]) if "mono_ns" in c else None
            released.add((c["joint"], int(c["send_ns"]), receipt))
    return sorted(released, key=lambda key: (key[0], key[1] if key[2] is None else key[2], key[1]))


def response_trace(window, event, keys, sim=None):
    stamps = defaultdict(deque)
    for joint, stamp, receipt in keys:
        stamps[joint, stamp].append(receipt)
    trace = {}
    for row in estimate_response(window, event, sim)["joints"]:
        joint, stamp = row["joint"], row["command_ns"]
        key = joint, stamp, stamps[joint, stamp].popleft()
        trace[key] = row["real" if sim is None else "sim"]
    return trace


def native_mask(window, measured, group, start, end, covered):
    """Assign overlap to the first scored window. Host time distinguishes board reboots."""
    if group == "joint":
        t, board, host = measured["tj"], window["send_ns"], window["mono_ns"]
    else:
        t, board, host = measured["tu"], window["raw_imu_send_ns"], window["raw_imu_mono_ns"]
    keep = (t > start) & (t <= end)
    if not keep.any():
        return keep
    m = host[np.searchsorted(board, t)]
    i, j = np.flatnonzero(keep)[[0, -1]]
    low, high = (int(m[i]), int(t[i])), (int(m[j]), int(t[j]))
    # Each eligible window is a complete, densely sampled interval of the original stream.
    pos = bisect.bisect_left(covered, (low,))
    if pos and covered[pos - 1][1] >= low:
        pos -= 1
    last = pos
    while last < len(covered) and covered[last][0] <= high:
        a, b = covered[last]
        above = (m > a[0]) | ((m == a[0]) & (t >= a[1]))
        below = (m < b[0]) | ((m == b[0]) & (t <= b[1]))
        keep &= ~(above & below)
        low, high = min(low, a), max(high, b)
        last += 1
    covered[pos:last] = [(low, high)]
    return keep


def add_score(total, result, counts):
    # Pool sums of squares with native observation counts, including vector and angle RMSE.
    for group, n in counts.items():
        if not n:
            continue
        total["counts"][group] += n
        if group == "imu":
            parts = [("imu", result["imu"])]
        else:
            parts = [("aggregate", result["aggregate"]), *result["by_joint"].items()]
        for label, metrics in parts:
            sums = total["sums"][label]
            for name, value in metrics.items():
                sums[name] += n * np.square(value)


def finish_score(total):
    counts = dict(total["counts"])
    if not counts:
        return None

    def means(label, stream):
        return {
            field: np.sqrt(value / counts[stream]).tolist() for field, value in total["sums"][label].items()
        }

    return {
        "counts": counts,
        "aggregate": means("aggregate", "joint"),
        "imu": means("imu", "imu"),
        "by_joint": {name: means(name, "joint") for name in JOINTS},
    }


def projected_scores(robot, profile, window, event, keys, detail, traces, covered, totals, candidate):
    from calibration_fit import predict, prepare_window

    prepared = prepare_window(window)
    measured = prepared[5]
    start, end = int(prepared[0]), int(prepared[1])
    detail.update(t0_ns=start, t1_ns=end, initial_sample_age_ns=prepared[6])
    predictions = {}
    for model in MODELS if candidate else ("factory",):
        try:
            sim = predict(robot, prepared, profile["parameters"] if model == "calibrated" else None)
            result = score(measured, sim)
            detail[model] = result
            predictions[model] = sim
            if keys:
                traces[model] = response_trace(window, event, keys, sim)
            detail[model + "_status"] = "scored"
        except ERRORS as error:
            detail[model + "_status"] = "failed"
            detail[model + "_reason"] = str(error)
            return

    # Both predictions use identical independent initialization and publication clocks.
    # Aggregate on identical observations so a failed candidate cannot change the denominator.
    masks = {k: native_mask(window, measured, k, start, end, covered[k]) for k in ("joint", "imu")}
    counts = {k: int(mask.sum()) for k, mask in masks.items()}
    detail["unique_counts"] = counts
    if not any(counts.values()):
        return
    subset = dict(measured)
    for group, fields in (("joint", ("tj", "q", "dq", "tau")), ("imu", ("tu", "imu"))):
        # score() requires both nonempty native streams. A zero-count stream contributes zero weight.
        if counts[group]:
            subset.update({f: measured[f][masks[group]] for f in fields})
    for model, sim in predictions.items():
        if counts == detail[model]["counts"]:
            unique = detail[model]
        else:
            unique = score(subset, sim)
        add_score(totals[model], unique, counts)


def inspect_window(robot, profile, rec, covered, totals):
    session, event, w = rec["session"], rec["event"], rec["window"]
    keys = declarations(event)
    candidate = bool(profile["calibrated_joints"] or profile.get("identified_factory_joints"))
    detail = {
        "session": session,
        "split": rec["split"],
        "event": event["id"],
        "partial_before": event.get("partial_before"),
        "partial_after": event.get("partial_after"),
        "start_mono_ns": event.get("start_mono_ns"),
        "end_mono_ns": event.get("end_mono_ns"),
        "gaps": event.get("gaps", []),
        "reason": rec.get("reason", ""),
        "real_status": "no_releases" if not keys else "missing_window",
        "factory_status": "missing_window",
        "calibrated_status": "missing_window" if candidate else "unfitted",
        "factory": None,
        "calibrated": None,
        "unique_counts": {"joint": 0, "imu": 0},
    }
    traces = {}
    if w is not None:
        detail["factory_status"] = "not_run"
        if candidate:
            detail["calibrated_status"] = "not_run"
        if keys:
            try:
                traces["real"] = response_trace(w, event, keys)
                detail["real_status"] = "analyzed"
            except ERRORS as error:
                detail.update(real_status="invalid_measurements", real_reason=str(error))
        try:
            projected_scores(robot, profile, w, event, keys, detail, traces, covered, totals, candidate)
        except IneligibleWindow as error:
            detail.update(reason=str(error), factory_status="ineligible")
            if candidate:
                detail["calibrated_status"] = "ineligible"
        except ERRORS as error:
            detail.update(reason=str(error), factory_status="failed")
            if candidate:
                detail["calibrated_status"] = "failed"

    rows = []
    for key in keys:
        name, stamp, receipt = key
        row = {
            "session": session,
            "split": rec["split"],
            "event": event["id"],
            "joint": name,
            "command_ns": stamp,
            "command_mono_ns": receipt,
        }
        for trace in TRACES:
            reading = traces.get(trace, {}).get(key, {})
            row[trace + "_status"] = reading.get("status", detail[trace + "_status"])
            row[trace + "_delay_ms"] = reading.get("delay_ms")
            row[trace + "_lower_ms"], row[trace + "_upper_ms"] = reading.get("interval_ms") or (None, None)
            row[trace + "_channel"] = reading.get("channel")
        for model in MODELS:
            paired = row["real_status"] == row[model + "_status"] == "estimated"
            comparable = paired and row["real_channel"] == row[model + "_channel"]
            row[model + "_comparison"] = (
                "same_channel" if comparable else "different_channel" if paired else "unmeasurable"
            )
            row[model + "_minus_real_ms"] = (
                row[model + "_delay_ms"] - row["real_delay_ms"] if comparable else None
            )
        rows.append(row)
    return detail, rows


def median(values):
    return float(np.median(values)) if values else None


def joint_table(profile, releases, models):
    by_joint = defaultdict(list)
    for row in releases:
        by_joint[row["joint"]].append(row)
    diagnostics = profile.get("diagnostics", {}).get("by_joint", {})
    table = []
    for name in JOINTS:
        samples = by_joint[name]
        row = dict(
            joint=name,
            release_count=len(samples),
            fit_status=diagnostics.get(name, {}).get(
                "status", "fitted" if name in profile["calibrated_joints"] else "unfitted"
            ),
            **profile.get("parameters", {}).get(name, {}),
        )
        for trace in TRACES:
            observed = [r for r in samples if r[trace + "_status"] == "estimated"]
            row[trace + "_estimated"] = len(observed)
            row[trace + "_unmeasurable"] = len(samples) - len(observed)
            for field in ("delay", "lower", "upper"):
                row[f"{trace}_{field}_median_ms"] = median([r[f"{trace}_{field}_ms"] for r in observed])
            row[trace + "_status_counts"] = json.dumps(dict(Counter(r[trace + "_status"] for r in samples)))
        for model in MODELS:
            metrics = models[model]["by_joint"][name] if models[model] else {}
            row.update({model + "_" + key: metrics.get(key) for key in METRICS})
            errors = [r[model + "_minus_real_ms"] for r in samples if r[model + "_minus_real_ms"] is not None]
            row[model + "_same_channel_pairs"] = len(errors)
            row[model + "_delay_mae_ms"] = float(np.mean(np.abs(errors))) if errors else None
        paired = [r for r in samples if all(r[m + "_comparison"] == "same_channel" for m in MODELS)]
        row["paired_release_count"] = len(paired)
        for model in MODELS:
            row[model + "_paired_delay_mae_ms"] = (
                float(np.mean([abs(r[model + "_minus_real_ms"]) for r in paired])) if paired else None
            )
        table.append(row)
    return table


def dump_table(path, columns, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, result, joints):
    def fmt(value):
        return "—" if value is None else f"{value:.4g}"

    def bracket(r, trace):
        if r[trace + "_delay_median_ms"] is None:
            return "—"
        vals = [fmt(r[f"{trace}_{f}_median_ms"]) for f in ("delay", "lower", "upper")]
        return f"{vals[0]} [{vals[1]}, {vals[2]}]"

    labels = {
        "no_holdout_data": "无留出窗口数据",
        "no_eligible_holdout": "留出窗口缺少连续动力学输入",
        "partial_failure": "部分留出窗口分析失败",
        "factory_only": "已评估原厂模型，标定参数未识别",
        "compared": "已完成原厂和标定模型的独立留出对照",
    }
    if result["profile_status"] == "factory_confirmed":
        labels["compared"] = "独立留出对照已完成。训练中可辨识的关节均以原厂参数最优，冻结模型沿用原厂值"
    kind = {"real": "实机采集", "synthetic": "合成测试数据", "external": "外部数据"}.get(
        result.get("source_kind"), "来源未标记"
    )
    lines = [
        "# 留出场次标定对照",
        "",
        labels[result["status"]] + "。",
        "",
        f"数据来源为{kind}，设备为 {result.get('device') or '未标记'}。",
        "",
        (
            f"留出场次共 {len(result['holdout_sessions'])} 个，"
            f"原厂模型评分窗口 {result['window_counts']['factory_scored']} 个，"
            f"标定模型评分窗口 {result['window_counts']['calibrated_scored']} 个。"
            f"独立的关节指令起点共 {result['release_count']} 个。"
        ),
        "",
        "## 指令发布至首次关节响应",
        "",
        (
            "单位为 ms。每格给出各可测起点的延迟中位数，方括号给出采样下界和上界各自的中位数。"
            "实测与模型均按原始反馈时刻，取连续三个同向越阈样本中的首个。"
            "配对误差只统计三条轨迹均可测且首个越阈通道一致的起点。"
            "逐条起点、响应通道和不可测原因见 releases.csv。破折号表示缺少测量。"
        ),
        "",
        "| 关节 | 实测可测数 / 起点数 | 实测 | 原厂 | 标定 | 同通道配对数 | 配对延迟 MAE 原厂 / 标定 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in joints:
        pair = " / ".join(fmt(r[m + "_paired_delay_mae_ms"]) for m in MODELS)
        lines.append(
            f"| {r['joint']} | {r['real_estimated']} / {r['release_count']} | "
            + " | ".join(bracket(r, t) for t in TRACES)
            + f" | {r['paired_release_count']} | {pair} |"
        )
    lines += [
        "",
        "## 轨迹误差",
        "",
        (
            "只用窗口的初值和 MIT 指令推进模型。反馈按各自的板端发布时间评分。"
            "重复样本归入首个成功对照的窗口。RMSE 按原始样本数合并。"
        ),
        "",
        (
            "| 关节 | 该轴参数识别状态 | 位置 RMSE 原厂 / 标定 (rad) | 速度 RMSE 原厂 / 标定 (rad/s) | "
            "报告力矩与模型力矩 RMSE 原厂 / 标定 (Nm) |"
        ),
        "|---|---|---:|---:|---:|",
    ]
    for r in joints:
        vals = [" / ".join(fmt(r[m + "_" + field]) for m in MODELS) for field in METRICS]
        lines.append("| " + " | ".join([r["joint"], r["fit_status"], *vals]) + " |")
    lines += ["", "| IMU | 原厂 RMSE | 标定 RMSE |", "|---|---:|---:|"]
    for field, label in (
        ("acc_vector_rmse_m_s2", "合加速度 (m/s²)"),
        ("gyro_vector_rmse_rad_s", "角速度向量 (rad/s)"),
        ("orientation_rmse_deg", "姿态角差 (°)"),
    ):
        values = [fmt(result[m]["imu"].get(field)) if result[m] else "—" for m in MODELS]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += [
        "",
        (
            "每窗口误差、输入缺失和断流原因见 windows.jsonl。"
            "report.json 保留各轴 IMU 误差、去重后的样本数和模型来源。"
        ),
        "",
    ]
    path.write_text("\n".join(lines))


def evaluate(robot, profile, windows, out):
    """Write holdout evidence. The caller supplies disjoint capture identities and stages output."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    covered = defaultdict(lambda: defaultdict(list))
    totals = {m: {"counts": Counter(), "sums": defaultdict(lambda: defaultdict(float))} for m in MODELS}
    releases = {}
    counts = Counter()
    sessions = set()
    training_ids = {s["id"] if isinstance(s, dict) else s for s in profile.get("training_sessions", [])}
    with (out / "windows.jsonl").open("w") as journal:
        for rec in windows:
            if rec["split"] != "holdout":
                raise ValueError("Holdout evaluation requires split=holdout")
            session = rec["session"]
            if session in training_ids:
                raise ValueError("Training session supplied for holdout evaluation")
            sessions.add(session)
            detail, rows = inspect_window(robot, profile, rec, covered[session], totals)
            print(json.dumps(detail, ensure_ascii=False, allow_nan=False), file=journal)
            if rec["window"] is None and rec["event"]["id"] == "no_events":
                continue  # Session-level evidence that there were zero declared windows.
            counts["windows"] += 1
            counts["missing"] += int(rec["window"] is None)
            counts["failed"] += int(
                any(detail[m + "_status"] == "failed" for m in MODELS)
                or detail["real_status"] == "invalid_measurements"
                or rec["window"] is None
            )
            for model in MODELS:
                counts[model + "_scored"] += detail[model + "_status"] == "scored"
            for r in rows:
                k = (session, r["joint"], r["command_ns"], r["command_mono_ns"])
                # When overlapping extracts contain the same release, prefer the one with more evidence.
                rank = (r["real_status"] == "estimated", sum(r[m + "_status"] == "estimated" for m in MODELS))
                if k not in releases or rank > releases[k][0]:
                    releases[k] = (rank, r)
    rows = [r for _, r in releases.values()]
    models = {m: finish_score(totals[m]) for m in MODELS}
    joints = joint_table(profile, rows, models)
    dump_table(out / "per_joint.csv", joints[0].keys(), joints)
    columns = ["session", "split", "event", "joint", "command_ns", "command_mono_ns"]
    columns += [t + "_" + f for t in TRACES for f in ("status", "delay_ms", "lower_ms", "upper_ms", "channel")]
    columns += [m + "_" + f for m in MODELS for f in ("comparison", "minus_real_ms")]
    dump_table(out / "releases.csv", columns, rows)
    if counts["failed"]:
        status = "partial_failure"
    elif models["calibrated"]:
        status = "compared"
    elif models["factory"]:
        status = "factory_only"
    elif counts["windows"]:
        status = "no_eligible_holdout"
    else:
        status = "no_holdout_data"
    result = dict(
        status=status,
        profile_status=profile["status"],
        holdout_sessions=sorted(sessions),
        training_sessions=profile.get("training_sessions", []),
        calibrated_joints=profile["calibrated_joints"],
        model=getattr(robot, "sources", None),
        window_counts={
            k: counts[k] for k in ("windows", "missing", "failed", "factory_scored", "calibrated_scored")
        },
        release_count=len(rows),
        **models,
    )
    for field in (
        "source_kind",
        "device",
        "urdf_sha256",
        "model_fingerprint",
        "parameter_fingerprint",
        "profile_sha256",
        "identified_factory_joints",
    ):
        result[field] = profile.get(field)
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    write_markdown(out / "report.md", result, joints)
    return result
