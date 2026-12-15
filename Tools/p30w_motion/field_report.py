"""Assemble field evidence from frozen holdout evaluations and the original capture journals."""

import csv
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from replay import JOINTS


KEY = ("session", "joint", "command_ns", "command_mono_ns")
TRACES = ("real", "factory", "legacy", "refined")
READING = ("status", "delay_ms", "lower_ms", "upper_ms", "channel")
MODELS = TRACES[1:]


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def write_table(path, columns, rows):
    # UTF-8 BOM allows Excel to detect Chinese text on a field laptop.
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def json_rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def window_note(window):
    details = [window.get(f) for f in ("reason", "real_reason", "factory_reason", "calibrated_reason")]
    details += [f"{g.get('stream') or g.get('topic') or 'all'}/{g['kind']}" for g in window["gaps"]]
    details += [flag for flag in ("partial_before", "partial_after") if window.get(flag)]
    return " | ".join(dict.fromkeys(v for v in details if v))


class Evaluation:
    def __init__(self, path):
        self.report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        self.joints = {r["joint"]: r for r in csv_rows(path / "per_joint.csv")}
        self.edges = {}
        self.notes = {}
        for r in csv_rows(path / "releases.csv"):
            key = tuple(r[k] for k in KEY)  # Nanosecond integers above 2**53 stay exact.
            if key in self.edges:
                raise ValueError(f"同次评估出现重复指令边沿 {key}，原件 {path / 'releases.csv'}")
            self.edges[key] = r
            self.notes[r["session"], r["event"]] = ""

        self.bounds = defaultdict(list)
        self.joint_samples = 0
        self.support = hashlib.sha256()
        for w in json_rows(path / "windows.jsonl"):
            key = w["session"], w["event"]
            if key in self.notes:
                self.notes[key] = window_note(w)
            lo, hi = w.get("start_mono_ns"), w.get("end_mono_ns")
            if lo is not None and hi is not None and lo < hi:
                self.bounds[w["session"]].append((lo, hi, w["event"]))
            count = w["unique_counts"]["joint"]
            if count:
                self.joint_samples += count
                # Include identity and limits: equal sample counts can cover different windows.
                support = [*key, lo, hi, w.get("t0_ns"), w.get("t1_ns"), count]
                self.support.update(json.dumps(support).encode("utf-8") + b"\n")


def reading(row, trace, missing):
    if row is None:
        return dict(zip(READING, (missing, None, None, None, None)))
    return {f: row[f"{trace}_{f}"] or None for f in READING}


def same_reading(a, b):
    return (
        a["status"] == b["status"]
        and a["channel"] == b["channel"]
        and all(
            (None if a[k] is None else float(a[k])) == (None if b[k] is None else float(b[k]))
            for k in ("delay_ms", "lower_ms", "upper_ms")
        )
    )


def assess(observed, simulated):
    if observed["status"] != "estimated" or simulated["status"] != "estimated":
        return "unmeasurable", None
    if observed["channel"] != simulated["channel"]:
        return "different_channel", None
    return "same_channel", float(simulated["delay_ms"]) - float(observed["delay_ms"])


def edge_row(key, old, new):
    left = old.edges.get(key)
    right = new.edges.get(key) if new is not None else None
    base = left or right
    real = reading(base, "real", "missing_edge")
    factory = reading(base, "factory", "missing_edge")
    reason = []
    new_missing = "no_profile" if new is None else "missing_edge"
    new_real = reading(right, "real", new_missing)
    new_factory = reading(right, "factory", new_missing)
    traces = dict(
        real=real,
        factory=factory,
        legacy=reading(left, "calibrated", "missing_edge"),
        refined=reading(right, "calibrated", new_missing),
    )
    row = dict(zip(KEY, key))
    for label, ev, r in (("legacy", old, left), ("refined", new, right)):
        row[label + "_event"] = r["event"] if r else None
        row[label + "_window_note"] = ev.notes[r["session"], r["event"]] if r else None
    if left is None or (new is not None and right is None):
        reason.append("missing_edge")
    if left and right:
        if not same_reading(real, new_real):
            reason.append("real_estimate_mismatch")
            if new_real["status"] != "estimated":
                reason.append("refined_real/" + new_real["status"])
        if not same_reading(factory, new_factory):
            reason.append("factory_estimate_mismatch")
            if new_factory["status"] != "estimated":
                reason.append("refined_factory/" + new_factory["status"])
    for t, obs in {**traces, "refined_real": new_real, "refined_factory": new_factory}.items():
        row.update({t + "_" + k: v for k, v in obs.items()})
    active = MODELS if new is not None else MODELS[:-1]
    if real["status"] != "estimated":
        reason.append("real/" + real["status"])
    for t in MODELS:
        ref = new_real if t == "refined" else real
        comparison, error = assess(ref, traces[t])
        row[t + "_comparison"] = comparison
        row[t + "_minus_real_ms"] = error
        if t in active:
            if traces[t]["status"] != "estimated":
                reason.append(t + "/" + traces[t]["status"])
            elif comparison == "different_channel":
                reason.append(t + "/different_channel")
    row["common"] = int(not reason)
    row["exclusion"] = " | ".join(reason)
    return row


EDGE_COLUMNS = [*KEY, "legacy_event", "legacy_window_note", "refined_event", "refined_window_note"]
EDGE_COLUMNS += [f"{t}_{k}" for t in (*TRACES, "refined_real", "refined_factory") for k in READING]
EDGE_COLUMNS += [f"{t}_{k}" for t in MODELS for k in ("comparison", "minus_real_ms")]
EDGE_COLUMNS += ["common", "exclusion"]


def summarize_joint(name, edges, old, new):
    row = dict(joint=name, edge_count=len(edges))
    for t in TRACES:
        obs = [r for r in edges if r[t + "_status"] == "estimated"]
        row[t + "_estimated"] = len(obs)
        for field in ("delay", "lower", "upper"):
            row[f"{t}_{field}_median_ms"] = median(float(r[f"{t}_{field}_ms"]) for r in obs) if obs else None
    common = [r for r in edges if r["common"]]
    row["common_edges"] = len(common)
    for t in MODELS:
        key = t + "_minus_real_ms"
        errors = [abs(r[key]) for r in edges if r[key] is not None]
        row[t + "_pairs"] = len(errors)
        row[t + "_mae_ms"] = mean(errors) if errors else None
        row[t + "_common_mae_ms"] = (
            mean(abs(r[key]) for r in common) if common and (t != "refined" or new is not None) else None
        )
    for label, ev, trace in (
        ("factory", old, "factory"),
        ("legacy", old, "calibrated"),
        ("refined", new, "calibrated"),
    ):
        joint = ev.joints[name] if ev is not None else {}
        if label != "factory":
            row[label + "_fit_status"] = joint.get("fit_status", "no_profile")
        for metric in ("q_rmse_rad", "dq_rmse_rad_s"):
            row[label + "_" + metric] = joint.get(trace + "_" + metric) or None
    return row


def gap_category(kind):
    if kind in {"transport_outage", "ssh_outage"}:
        return "transport_outage"
    if kind in {
        "host_receive_gap",
        "device_publish_gap",
        "topic_silent",
        "queue_loss",
        "recording_interrupted",
        "stream_missing",
        "stream_missing_head",
        "stream_missing_tail",
    }:
        return "stream_gap"
    # Flat IMU values, non-monotonic clocks and re-established MIT baselines have different meanings.
    return "quality_note"


def journal_records(path):
    """An interrupted supplementary journal must not hide the verified recording and scores."""
    with path.open("rb") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("预期日志对象")
                yield record
            except (ValueError, UnicodeError) as exc:
                yield dict(kind="unreadable_evidence", category="unavailable", line=line_no, reason=str(exc))


def stream_evidence(source, bounds):
    folder, info = source.root, source.info
    journal = "command_events/gaps.jsonl"
    starts = sorted(lo for lo, _, _ in bounds)
    ends = sorted(hi for _, hi, _ in bounds)

    def overlap(lo, hi):
        if lo is None:
            return None
        if hi is None:
            return len(starts) - bisect_right(ends, lo)
        if hi == lo:
            return bisect_right(starts, lo) - bisect_right(ends, lo)
        return bisect_left(starts, hi) - bisect_right(ends, lo)

    status = info["analysis_status"]
    if status == "no_packets":
        path = folder / "capture.json"
        capture = json.loads(path.read_text(encoding="utf-8"))
        yield dict(
            kind="no_packets",
            category="capture",
            source="capture.json",
            start_mono_ns=capture.get("start_mono_ns"),
            end_mono_ns=capture.get("stop_mono_ns"),
            frames=capture["frames"],
            state=capture.get("state"),
            reason=capture.get("reason"),
            transport_up=capture.get("transport_up"),
            overlap_windows=0,
        )
    if (folder / journal).is_file():
        for g in journal_records(folder / journal):
            yield dict(
                g,
                source=journal,
                category=g.get("category") or gap_category(g["kind"]),
                overlap_windows=overlap(g.get("start_mono_ns"), g.get("end_mono_ns")),
            )
    elif status != "no_packets":
        kind = "archive_without_gap_journal" if status == "historical_reference" else "missing_gap_journal"
        yield dict(kind=kind, category="unavailable", source=journal, overlap_windows=None)

    for name in ("events.jsonl", "tunnel.jsonl"):
        path = folder / name
        if not path.is_file():
            continue
        # Include link evidence outside the extracted raw shards, also on a zero-packet run.
        for evt in journal_records(path):
            kind = evt.get("event")
            if evt.get("kind") == "unreadable_evidence":
                yield dict(evt, source=name, overlap_windows=None)
            elif kind in {
                "ssh_down",
                "ssh_up",
                "transport_down",
                "transport_up",
                "topic_silent",
                "topic_resumed",
                "queue_loss",
            }:
                mono = evt.get("host_mono_ns")
                category = (
                    "stream_event"
                    if kind in {"topic_silent", "topic_resumed", "queue_loss"}
                    else "link_event"
                )
                yield dict(
                    evt, kind=kind, category=category, source=name, overlap_windows=overlap(mono, mono)
                )


def format_number(v):
    return "—" if v is None or v == "" else f"{float(v):.4g}"


def bracket(row, trace):
    if not row[trace + "_estimated"]:
        return "—"
    vals = [format_number(row[f"{trace}_{f}_median_ms"]) for f in ("delay", "lower", "upper")]
    return f"{vals[0]} [{vals[1]}, {vals[2]}]"


STATUS = {
    "compared": "已完成模型对照",
    "factory_only": "仅有原厂预测",
    "partial_failure": "部分窗口分析失败",
    "no_holdout_data": "无可验证窗口",
    "no_eligible_holdout": "无连续动力学输入",
    "fitted": "已识别",
    "factory_best": "原厂值最优",
    "unidentifiable": "参数不可区分",
    "insufficient_excitation": "激励不足",
    "no_improvement": "改善不足",
    "unfitted": "未识别",
    "no_profile": "未提供",
    "complete": "分析完成",
    "no_packets": "零报文",
    "historical_reference": "历史参考片段",
    "no_changes": "未见指令变化",
    "no_comparable_commands": "无连续可比指令",
    "calibrated": "已识别部分参数",
    "factory_confirmed": "可辨识轴沿用原厂值",
}


def describe(code):
    return STATUS.get(code, code)


def markdown(path, axes, sources, old, new, profiles, evidence):
    reports = [("旧参数", old, profiles[0])]
    if new is not None:
        reports.append(("细化参数", new, profiles[1]))
    totals = Counter()
    for row in axes:
        for key in ("edge_count", "real_estimated", "common_edges", "factory_pairs"):
            totals[key] += row[key]
    lines = ["# P30W 现场动作报告", ""]
    kinds = {"synthetic": "合成测试", "real": "实机采集", "external": "外部来源"}
    for src in sources:
        info = src.info
        lines.append(
            f"- 场次 `{info['id']}`，{kinds.get(info.get('source_kind'), '来源未标记')}，"
            f"设备 {info.get('device') or '未标记'}，{describe(info['analysis_status'])}。"
        )
    lines += [
        "",
        f"本次共有 {totals['edge_count']} 个逐轴指令边沿，实测可估计 {totals['real_estimated']} 个。"
        f"原厂与实测同通道 {totals['factory_pairs']} 个，模型共同可比 {totals['common_edges']} 个。",
        "",
    ]
    for name, ev, profile in reports:
        c = ev.report["window_counts"]
        lines.append(
            f"- {name}{describe(ev.report['status'])}。共 {c['windows']} 窗，缺失 {c['missing']}，"
            f"失败或缺失 {c['failed']}。原厂评分 {c['factory_scored']} 窗，候选评分 {c['calibrated_scored']} 窗，"
            f"去重关节样本 {ev.joint_samples}。训练 {len(profile.get('training_sessions', []))} 场，"
            f"识别后更新 {len(profile['calibrated_joints'])} 轴，"
            f"辨识为原厂值 {len(profile.get('identified_factory_joints', []))} 轴。"
        )
    if new is None:
        lines.append("- 本次只评估旧版冻结协议，细化模型栏留空。")
    if all(not (p["calibrated_joints"] or p.get("identified_factory_joints")) for _, _, p in reports):
        lines += ["", "本次没有已辨识的候选模型。可用原厂单独配对数和 MAE 核对已有的实测响应。"]
    if new is not None and old.support.digest() != new.support.digest():
        lines += [
            "",
            "**轨迹评分覆盖不同。** 两份评估的原生关节样本来自不同的窗口或范围，"
            "各自的 RMSE 不能直接用于判定改善。分别见根目录及 refined/ 的 per_joint.csv、windows.jsonl。",
        ]
    lines += [
        "",
        "## 指令边沿至首次可见响应",
        "",
        "单位为 ms。按板端 MIT 发布时刻至连续三个同向越阈反馈样本中的首帧计算。"
        "每格为可测边沿的延迟中位数 [采样下界中位数, 采样上界中位数]。各列可测数可不同。"
        "空格或破折号表示无结果。",
        "",
        "| 轴 | 实测数 / 边沿 | 实测 | 原厂 | 旧参数 | 细化参数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in axes:
        lines.append(
            f"| {r['joint']} | {r['real_estimated']} / {r['edge_count']} | "
            + " | ".join(bracket(r, t) for t in TRACES)
            + " |"
        )
    lines += [
        "",
        "## 同通道延迟误差",
        "",
        "原厂单独配对使用原厂与实测均可测、首个响应通道相同的边沿。"
        "共同 MAE 使用所有本次参评模型与实测均可测、通道一致的相同边沿。"
        "跨评估选取窗口造成实测或原厂读数冲突时，保留两份原件并剔除该项。",
        "",
        "| 轴 | 原厂单独配对数 | 原厂单独 MAE (ms) | 共同边沿数 | 共同 MAE 原厂 / 旧 / 细化 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in axes:
        vals = " / ".join(format_number(r[t + "_common_mae_ms"]) for t in MODELS)
        lines.append(
            f"| {r['joint']} | {r['factory_pairs']} | {format_number(r['factory_mae_ms'])} | "
            f"{r['common_edges']} | {vals} |"
        )
    lines += [
        "",
        "## 位置和速度轨迹",
        "",
        "模型自窗口初始状态按指令推进，位置和速度按原生关节反馈样本汇总 RMSE。"
        "候选模型可用时，未识别轴仍沿用该轴原厂值；相邻轴参数变化也可能改变其预测。",
        "",
        "| 轴 | 旧参数 / 细化参数识别状态 | q RMSE 原厂 / 旧 / 细化 (rad) | dq RMSE 原厂 / 旧 / 细化 (rad/s) |",
        "|---|---|---:|---:|",
    ]
    for r in axes:
        metrics = [
            " / ".join(format_number(r[t + "_" + m]) for t in MODELS) for m in ("q_rmse_rad", "dq_rmse_rad_s")
        ]
        lines.append(
            f"| {r['joint']} | {describe(r['legacy_fit_status'])} / {describe(r['refined_fit_status'])} | "
            + " | ".join(metrics)
            + " |"
        )
    lines += [
        "",
        "## 复核文件",
        "",
        "- [现场逐轴.csv](现场逐轴.csv) 包含全部 16 轴。real、factory、legacy、refined 依次为实测、原厂、"
        "旧参数、细化参数。estimated 是可测数，pairs 是对应模型单独配对数，common_edges 是共同分母。"
        "lower、upper 给出响应越阈的采样边界。",
        "- [现场边沿.csv](现场边沿.csv) 保留逐条状态、板端与主机时戳、响应通道、采样上下界、窗口编号和模型减实测的差。"
        "refined_real、refined_factory 保留细化评估读取的两条基准。",
        "- [不可测边沿.csv](不可测边沿.csv) 仅列出实测响应未能估计的边沿（real_status）。",
        "- [未配对边沿.csv](未配对边沿.csv) 列出全部未进入共同分母的边沿，包括实测可读但模型缺测、"
        "通道不同或两份评估对基准读数给出不同结果的边沿。exclusion 为剔除原因，"
        "window_note 给出该窗缺流、缺件或截短记录。unfitted 表示缺少可评估模型，missing_window 表示声明的窗口缺失，"
        "different_channel 表示首个响应分别出现在不同的 q 或 dq 通道。",
        f"- [断流.jsonl](断流.jsonl) 含全场数据流缺口 {evidence['stream_gap']} 条、传输中断区间 "
        f"{evidence['transport_outage']} 条、链路事件 {evidence['link_event']} 条、话题与队列事件 {evidence['stream_event']} 条和质量注记 "
        f"{evidence['quality_note']} 条。零报文记录 {evidence['capture']} 条，缺失或无法解读的来源 {evidence['unavailable']} 条。记录可重叠。"
        "overlap_windows 为相交的指令窗口数，0 包括窗口外的记录。"
        "stream 与 topic 标识数据流，source 为原件路径。零报文表示本机未收到数据。供电状态需要独立证据。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def publish(out, sources, legacy_profile, fine_profile=None):
    """Publish inside the caller's staged output after the requested evaluations have finished."""
    out = Path(out)
    sources = list(sources)
    old = Evaluation(out)
    new = Evaluation(out / "refined") if fine_profile is not None else None
    keys = dict.fromkeys(old.edges)
    if new is not None:
        keys.update(dict.fromkeys(new.edges))
    groups = defaultdict(list)
    for key in keys:
        groups[key[1]].append(edge_row(key, old, new))
    axes = [summarize_joint(j, groups[j], old, new) for j in JOINTS]
    write_table(out / "现场逐轴.csv", axes[0].keys(), axes)
    write_table(out / "现场边沿.csv", EDGE_COLUMNS, (r for j in JOINTS for r in groups[j]))
    write_table(
        out / "不可测边沿.csv",
        EDGE_COLUMNS,
        (r for j in JOINTS for r in groups[j] if r["real_status"] != "estimated"),
    )
    write_table(
        out / "未配对边沿.csv", EDGE_COLUMNS, (r for j in JOINTS for r in groups[j] if not r["common"])
    )
    counts = Counter()
    with (out / "断流.jsonl").open("w", encoding="utf-8") as file:
        for src in sources:
            bounds = set(old.bounds[src.info["id"]])
            if new is not None:
                bounds.update(new.bounds[src.info["id"]])
            for item in stream_evidence(src, bounds):
                record = dict(item, session=src.info["id"], source_root=str(src.root))
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                counts[item["category"]] += 1
    markdown(out / "现场报告.md", axes, sources, old, new, (legacy_profile, fine_profile), counts)
