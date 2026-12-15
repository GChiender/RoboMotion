"""Compare three frozen P30W models on two synthetic holdouts."""
import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
MODES = ("baseline", "hip_fixed", "fine")
COHORTS = ("original", "new")
NAMES = {"original": "原留出", "new": "新动作留出"}
JOINTS = tuple(f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR")
               for part in ("hip", "thigh", "calf", "foot"))
MISSED = ("RL_calf_joint", "FR_calf_joint", "FR_foot_joint", "RR_thigh_joint", "RR_calf_joint")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"非有限数值 {value!r}")
    return result


@dataclass(frozen=True)
class Trace:
    status: str
    channel: str
    delay: float | None
    lower: float | None
    upper: float | None

    @classmethod
    def read(cls, row, prefix):
        tr = cls(row[prefix + "_status"], row[prefix + "_channel"],
                 *(number(row[prefix + k]) for k in ("_delay_ms", "_lower_ms", "_upper_ms")))
        if tr.status == "estimated" and (tr.channel not in ("q", "dq") or tr.delay is None):
            raise ValueError(f"可测越阈记录缺少时刻或通道 {tr}")
        return tr


@dataclass
class Edge:
    joint: str
    phase: str
    real: Trace | None
    models: dict


def compare_edges(rows_by_mode, phase_by_edge, session):
    """Keep the full outer join. A missing edge cannot contribute to a paired MAE."""
    entries = {}
    extracted = set()
    for mode in MODES:
        for raw in rows_by_mode[mode]:
            joint, board = raw["joint"], int(raw["command_ns"])
            key = (raw["session"], joint, board, int(raw["command_mono_ns"]))
            if key[0] != session or raw["split"] != "holdout" or (joint, board) not in phase_by_edge:
                raise ValueError(f"边沿不属于该留出计划 {key}")
            extracted.add((joint, board))
            feedback = Trace.read(raw, "real")
            if key not in entries:
                entries[key] = Edge(joint, phase_by_edge[joint, board], feedback, {})
            edge = entries[key]
            if mode in edge.models:
                raise ValueError(f"{mode} 发布边沿重复 {key}")
            if edge.real != feedback:
                raise ValueError(f"同一边沿的合成反馈不一致 {key}")
            edge.models[mode] = Trace.read(raw, "calibrated")
    unseen = [Edge(joint, phase_by_edge[joint, board], None, {})
              for joint, board in sorted(phase_by_edge.keys() - extracted)]
    return [entries[key] for key in sorted(entries)] + unseen


def timing(edges):
    measured = {m: [] for m in MODES}
    individual = {m: 0 for m in MODES}
    errors = {m: [] for m in MODES}
    real_delays = []
    missing = unmeasurable = different = 0
    for edge in edges:
        real = edge.real
        observed = real is not None and real.status == "estimated"
        if observed:
            real_delays.append(real.delay)
        paired = []
        for mode, trial in edge.models.items():
            if trial.status == "estimated":
                measured[mode].append(trial.delay)
                if observed and trial.channel == real.channel:
                    individual[mode] += 1
                    paired.append(mode)
        if len(edge.models) != len(MODES):
            missing += 1
        elif not observed or any(t.status != "estimated" for t in edge.models.values()):
            unmeasurable += 1
        elif len(paired) != len(MODES):
            different += 1
        else:
            for mode in MODES:
                errors[mode].append(abs(edge.models[mode].delay - real.delay))
    common = len(errors["baseline"])
    out = dict(total=len(edges), measurable_real=len(real_delays),
               real_observed_median_ms=median(real_delays) if real_delays else None,
               common_pairs=common, noncomparable=len(edges) - common,
               missing_model_row=missing, unmeasurable=unmeasurable, different_channel=different)
    for mode in MODES:
        values = measured[mode]
        out[mode + "_measurable"] = len(values)
        out[mode + "_observed_median_ms"] = median(values) if values else None
        out[mode + "_same_channel"] = individual[mode]
        out[mode + "_mae_ms"] = mean(errors[mode]) if common else None
    return out


def check_frozen(original, new):
    if original != new:
        raise ValueError("同一方案两场使用的冻结参数文件内容不同")


def read_mode(folder):
    profile, report = [read_json(folder / name) for name in ("profile.json", "report.json")]
    if (report["profile_sha256"] != profile["profile_sha256"]
            or report["parameter_fingerprint"] != profile["parameter_fingerprint"]
            or report["status"] != "compared"
            or any(obj["source_kind"] != "synthetic" for obj in (report, profile))):
        raise ValueError(f"评分结果与合成参数来源不一致 {folder}")
    releases, joints = [read_csv(folder / name) for name in ("releases.csv", "per_joint.csv")]
    by_joint = {r["joint"]: r for r in joints}
    if (len(joints) != len(JOINTS) or set(by_joint) != set(JOINTS)
            or set(profile["parameters"]) != set(JOINTS) or len(releases) != report["release_count"]):
        raise ValueError(f"评分的轴或边沿数量不一致 {folder}")
    for joint, summary in by_joint.items():
        param = profile["parameters"][joint]
        if (number(summary["delay_ms"]) != param["delay_ms"]
                or number(summary["extra_damping_nm_s_rad"]) != param["extra_damping_nm_s_rad"]
                or int(summary["release_count"]) != sum(r["joint"] == joint for r in releases)):
            raise ValueError(f"逐轴汇总与冻结参数或边沿数不一致 {folder} {joint}")
    return dict(profile=profile, report=report, releases=releases, by_joint=by_joint)


def study(base):
    truth_dirs = {"original": HERE.parent / "全轴合成验证" / "fixtures", "new": base / "新动作"}
    truth = {c: read_json(path / "truth.json") for c, path in truth_dirs.items()}
    settings = truth["original"]["changed_axes"]
    if set(settings) != set(JOINTS) or settings != truth["new"]["changed_axes"]:
        raise ValueError("两场的 16 轴预设输入参数不同")
    runs = {c: {m: read_mode(base / "results" / c / m) for m in MODES} for c in COHORTS}
    for m in MODES:
        check_frozen(runs["original"][m]["profile"], runs["new"][m]["profile"])

    rows, samples, sessions = [], {}, {}
    for cohort in COHORTS:
        by_mode = runs[cohort]
        session, = by_mode["baseline"]["report"]["holdout_sessions"]
        sessions[cohort] = session
        for mode, run in by_mode.items():
            train = {s["id"] for s in run["profile"]["training_sessions"]}
            if session in train or run["report"]["holdout_sessions"] != [session]:
                raise ValueError(f"留出场次与训练或其他方案不一致 {cohort} {mode}")
        truth_key = "synthetic_holdout" if cohort == "original" else "holdout"
        truth_edges = truth[cohort]["releases"][truth_key]
        phases = {(r["joint"], int(r["issued_board_ns"])): r["phase"] for r in truth_edges}
        if (len(phases) != len(truth_edges) or set(phases.values()) != {"on", "off"}
                or {j for j, _ in phases} != set(JOINTS)):
            raise ValueError(f"留出场次真值边沿缺失或重复 {cohort}")
        samples[cohort] = compare_edges({m: by_mode[m]["releases"] for m in MODES}, phases, session)
        for joint in JOINTS:
            expected = settings[joint]["delay_ms"]
            selected = [edge for edge in samples[cohort] if edge.joint == joint]
            row = dict(cohort=cohort, session=session, joint=joint, set_delay_ms=expected,
                       set_extra_damping_nm_s_rad=settings[joint]["extra_damping_nm_s_rad"],
                       scheduled_edges=sum(j == joint for j, _ in phases),
                       **timing(selected))
            for mode, run in by_mode.items():
                summary = run["by_joint"][joint]
                param = run["profile"]["parameters"][joint]
                row[mode + "_fitted_delay_ms"] = param["delay_ms"]
                row[mode + "_fit_minus_set_ms"] = param["delay_ms"] - expected
                row[mode + "_extra_damping_nm_s_rad"] = param["extra_damping_nm_s_rad"]
                row[mode + "_fit_status"] = summary["fit_status"]
                for metric in ("q_rmse_rad", "dq_rmse_rad_s"):
                    row[mode + "_" + metric] = number(summary["calibrated_" + metric])
            rows.append(row)
    if sessions["original"] == sessions["new"]:
        raise ValueError("两场评分使用了同一留出场次")
    return rows, samples, runs


def fmt(value):
    return "—" if value is None else f"{value:.5g}"


def triple(row, suffix):
    return " / ".join(fmt(row[m + "_" + suffix]) for m in MODES)


def table(headers, data):
    return ["| " + " | ".join(str(x) for x in cells) + " |"
            for cells in (headers, ["---"] * len(headers), *data)]


def markdown(rows, samples, runs):
    reference = {r["joint"]: r for r in rows if r["cohort"] == "original"}
    hip = reference["RR_hip_joint"]
    lines = ["# P30W 髋轴与延迟细网格验证", "",
             "表内三组数值均按 **旧基线 / 固定髋阻尼 / 固定髋阻尼加 1 ms 网格** 排列。"
             "基线使用上次已标定模型的输出。后两组将四个髋轴的附加阻尼固定为零，保留模型原有阻尼。"
             "参数在同一训练场上估计，每种方案在两场验证中复用同一冻结文件。", "",
             f"右后髋（RR_hip_joint）的设定输入延迟为 {fmt(hip['set_delay_ms'])} ms，"
             f"三种方案实际使用 {triple(hip, 'fitted_delay_ms')} ms。"
             f"与设定相符的轴数依次为 "
             + " / ".join(str(sum(r[m + "_fit_minus_set_ms"] == 0 for r in reference.values()))
                          for m in MODES) + "（共 16 轴）。", "",
             "## 两场留出的整体结果", "",
             "越阈误差 MAE 按共同边沿等权汇总，单位 ms。位置与速度 RMSE 取动力学报告对全部已评分窗口的汇总，"
             "单位分别为 rad、rad/s，包含其他关节受激时的耦合响应。", ""]
    totals = []
    for c in COHORTS:
        stats = timing(samples[c])
        reports = [runs[c][m]["report"] for m in MODES]
        aggregate = [report["calibrated"]["aggregate"] for report in reports]
        totals.append([NAMES[c], f"{stats['common_pairs']}/{stats['total']}", triple(stats, "mae_ms"),
                       *[" / ".join(fmt(g[key]) for g in aggregate) for key in ("q_rmse_rad", "dq_rmse_rad_s")],
                       " / ".join(str(r["window_counts"]["calibrated_scored"]) for r in reports)])
    lines += table(["验证场", "共同 / 全部边沿", "越阈 MAE", "位置 RMSE", "速度 RMSE", "已评分窗口数"], totals)
    original = runs["original"]["baseline"]["releases"]
    historical = [r for r in original if all(r[t + "_status"] == "estimated"
                  and r[t + "_channel"] == r["real_channel"] for t in ("real", "factory", "calibrated"))]
    if historical:
        historical_mae = mean(abs(float(r["real_delay_ms"]) - float(r["calibrated_delay_ms"]))
                              for r in historical)
        lines += ["", f"上次报告要求原厂默认模型也在反馈同通道越阈，因此旧标定模型在 "
                  f"{len(historical)}/{len(original)} 个边沿上的 MAE 为 {fmt(historical_mae)} ms。"
                  "本表共同分母取旧基线、固定髋阻尼、加细网格三个标定模型与合成反馈的交集。"]
    for c in COHORTS:
        rr = next(r for r in rows if r["cohort"] == c and r["joint"] == "RR_hip_joint")
        lines += ["", f"**{NAMES[c]}右后髋**共 {rr['total']} 个边沿，其中 {rr['common_pairs']} 个进入共同配对。"
                  f"三种方案的越阈 MAE 为 {triple(rr, 'mae_ms')} ms，"
                  f"合成反馈的可测越阈中位数为 {fmt(rr['real_observed_median_ms'])} ms。"]
    lines += ["", "## 上次存在 2 ms 拟合误差的五个轴", "",
              "表中偏差为冻结输入延迟减去生成器设定，单位 ms。两场验证使用同一组参数。", ""]
    lines += table(["关节", "设定", "旧基线偏差", "固定髋阻尼偏差", "再细化网格偏差"],
                   [[j, fmt(reference[j]["set_delay_ms"]),
                     *[fmt(reference[j][m + "_fit_minus_set_ms"]) for m in MODES]] for j in MISSED])
    lines += ["", "## 留出边沿的配对与覆盖", "",
              "以场次、关节、指令板端时间和单调时间四项对齐发布边沿。反馈及三种预测均可测，"
              "且在同一 q 或 dq 通道越阈，才进入三种 MAE 的共同分母。"
              "单方案配对只要求该方案与反馈同通道。排除原因按缺记录、不可测、通道不同依次互斥计数。"
              "接通与撤销方向取自两份生成器真值。", ""]
    coverage = []
    for c in COHORTS:
        for phase, name in (("on", "接通"), ("off", "撤销"), (None, "全部")):
            group = timing([e for e in samples[c] if phase is None or e.phase == phase])
            coverage.append([NAMES[c], name, group["total"], group["measurable_real"], triple(group, "measurable"),
                             triple(group, "same_channel"), group["common_pairs"], group["noncomparable"],
                             f"{group['missing_model_row']} / {group['unmeasurable']} / {group['different_channel']}",
                             triple(group, "mae_ms")])
    lines += table(["验证场", "边沿", "总计", "反馈可测", "模型可测", "单方案配对", "共同", "未共同",
                    "缺记录 / 不可测 / 异通道", "共同 MAE (ms)"], coverage)
    for c in COHORTS:
        excluded = Counter(edge.real.status for edge in samples[c]
                           if edge.real is not None and edge.real.status != "estimated")
        if excluded:
            detail = "、".join(f"{key} × {value}" for key, value in sorted(excluded.items()))
            lines += ["", f"{NAMES[c]}合成反馈不可测的原因计数为 {detail}。"]
    lines += ["", "`preexisting_motion` 表示指令边沿前该轴已经运动，无法把后续越阈归因于这一条指令。"]
    for c in COHORTS:
        part = [r for r in rows if r["cohort"] == c]
        lines += ["", f"## {NAMES[c]}逐轴结果", "",
                  f"场次 `{part[0]['session']}`。设定和拟合为输入生效延迟，"
                  "观测为从指令发布到首次同向越阈的延迟，取各轨迹可测边沿中位数，单位 ms。"
                  "MAE 先在共同边沿逐条取绝对误差，再取均值。破折号及 CSV 空值表示无可用数值。", ""]
        lines += table(["关节", "设定", "拟合", "反馈观测", "模型观测", "共同 / 全部", "未共同", "共同 MAE"],
                       [[r["joint"], fmt(r["set_delay_ms"]), triple(r, "fitted_delay_ms"),
                         fmt(r["real_observed_median_ms"]), triple(r, "observed_median_ms"),
                         f"{r['common_pairs']}/{r['total']}", r["noncomparable"], triple(r, "mae_ms")]
                        for r in part])
        lines += ["", *table(["关节", "反馈可测", "模型可测", "单方案配对", "位置 RMSE (rad)", "速度 RMSE (rad/s)"],
                             [[r["joint"], r["measurable_real"], triple(r, "measurable"), triple(r, "same_channel"),
                               triple(r, "q_rmse_rad"), triple(r, "dq_rmse_rad_s")] for r in part])]
    lines += ["", "## 适用范围与复算", "",
              "这是同一 MuJoCo 动力学模型家族、预设延迟和单轴脉冲下的合成验证。"
              "2 ms 周期的反馈给出离散越阈观测，细化到 1 ms 的是输入参数搜索。"
              f"生成器对四髋施加的附加阻尼为 {fmt(hip['set_extra_damping_nm_s_rad'])} N·m·s/rad，"
              f"细网格模型固定为 {fmt(hip['fine_extra_damping_nm_s_rad'])} N·m·s/rad。"
              "完整轨迹仍有位置和速度残差。"
              "实体电机、真实通讯延迟和行走接地工况需另行实测。", "",
              "在本目录运行 `python3 compare_results.py` 可重建本报告和 [32 行逐轴 CSV](逐轴结果.csv)。"
              "旧留出设定位于脚本上级目录的 `全轴合成验证/fixtures/truth.json`，新动作见[新场真值](新动作/truth.json)。"
              "逐边沿原始记录、逐轴汇总、冻结参数和动力学报告在 "
              "[原留出评分](results/original) 和 [新动作评分](results/new) 的三种方案子目录内。", ""]
    return "\n".join(lines)


def write(base):
    rows, samples, runs = study(base)
    report = markdown(rows, samples, runs)
    with (base / "逐轴结果.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (base / "逐轴结果.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE)
    write(parser.parse_args().directory.resolve())
