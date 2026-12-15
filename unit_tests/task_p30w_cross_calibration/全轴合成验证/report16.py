"""Build the standalone 16-axis synthetic evidence tables from the completed validation runs."""
import argparse
import csv
import json
import math
import shlex
from collections import Counter
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
JOINTS = [f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR")
          for part in ("hip", "thigh", "calf", "foot")]
TRACES = ("real", "factory", "calibrated")
MODELS = ("factory", "calibrated")
LABELS = {"real": "合成反馈", "factory": "原厂", "calibrated": "标定"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_axes(names, source):
    counts = Counter(iter(names))
    missing = set(JOINTS) - counts.keys()
    extra = counts.keys() - set(JOINTS)
    duplicates = [name for name, n in counts.items() if n > 1]
    if missing or extra or duplicates:
        raise ValueError(f"{source} 关节集合错误，缺少 {sorted(missing)}，多出 {sorted(extra)}，重复 {duplicates}")


def number(value):
    if value is None or value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"非有限数值 {value!r}")
    return result


def fmt(value):
    return "—" if value is None else f"{value:.5g}"


def pair_statistics(releases):
    pairs = [r for r in releases if all(r[t + "_status"] == "estimated" for t in TRACES)
             and r["real_channel"] in ("q", "dq")
             and all(r[m + "_channel"] == r["real_channel"] for m in MODELS)]
    if not pairs:
        return 0, None, None
    errors = [mean(abs(float(r[m + "_delay_ms"]) - float(r["real_delay_ms"])) for r in pairs)
              for m in MODELS]
    return len(pairs), *errors


def truth_edges(truth, session):
    # Source keys are capture directory names. Session IDs come from the decoded metadata.
    return truth["releases"][Path(session["origin"]).name]


def repeats(edges, measured):
    pulses = {}
    for e in edges:
        pulse = pulses.setdefault(e["segment"], {})
        if e["phase"] in pulse:
            raise ValueError(f"重复动作边沿 {e}")
        pulse[e["phase"]] = e
    names = []
    for segment, pulse in sorted(pulses.items()):
        on, off = pulse["on"], pulse["off"]
        event_ids = [measured.get((e["joint"], int(e["issued_board_ns"])), {}).get("event", "缺")
                     for e in (on, off)]
        names.append(f"{segment:02d} ({on['effort_nm']:+g} Nm, {'/'.join(event_ids)})")
    return names


def prepare(base):
    validation, frozen = base / "验证", base / "冻结复算"
    truth = read_json(base / "fixtures/truth.json")
    check_axes(truth["changed_axes"], "truth.changed_axes")
    settings = [v["delay_ms"] for v in truth["changed_axes"].values()]
    if len(set(settings)) != len(JOINTS):
        raise ValueError("16 轴输入延迟设定须各异")
    source = csv_rows(validation / "per_joint.csv")
    check_axes([r["joint"] for r in source], "per_joint.csv")
    summaries = {r["joint"]: r for r in source}
    releases = csv_rows(validation / "releases.csv")
    profile, report, split = [read_json(validation / name) for name in
                              ("profile.json", "report.json", "split.json")]
    for name in ("profile.json", "report.json", "per_joint.csv", "releases.csv"):
        if (validation / name).read_bytes() != (frozen / name).read_bytes():
            raise ValueError(f"冻结复算结果不同 {name}")
    frozen_split = read_json(frozen / "split.json")
    if (split["frozen"] or not frozen_split["frozen"]
            or any(split[key] != frozen_split[key] for key in ("training", "validation", "profile_sha256"))
            or not split["profile_sha256"] == profile["profile_sha256"] == report["profile_sha256"]):
        raise ValueError("冻结复算的来源、分组或参数不同")
    train, = split["training"]
    holdout, = split["validation"]
    if (train["id"] == holdout["id"] or train["origin"] == holdout["origin"]
            or train["raw_stream_sha256"] == holdout["raw_stream_sha256"]
            or profile["training_sessions"] != split["training"]
            or report["holdout_sessions"] != [holdout["id"]]
            or any(obj["source_kind"] != "synthetic" for obj in (truth, profile, report, train, holdout))):
        raise ValueError("训练、留出及模型来源核对失败")
    if len(releases) != report["release_count"] or any(
            r["joint"] not in JOINTS or r["session"] != holdout["id"] or r["split"] != "holdout" for r in releases):
        raise ValueError("留出起点数量、场次或轴名不一致")
    measured = {(r["joint"], int(r["command_ns"])): r for r in releases}
    expected = {(e["joint"], int(e["issued_board_ns"])) for e in truth_edges(truth, holdout)}
    if len(measured) != len(releases) or measured.keys() - expected:
        raise ValueError("留出起点重复或与设定的指令时刻不一致")
    check_axes(profile["parameters"].keys(), "profile.parameters")
    grid = sorted(profile["diagnostics"]["delay_grid_ms"])
    midpoints = {(a + b) / 2 for a, b in zip(grid, grid[1:])}
    rows = []
    for joint in JOINTS:
        summary, setting = summaries[joint], truth["changed_axes"][joint]
        param = profile["parameters"][joint]
        diag = profile["diagnostics"]["by_joint"][joint]
        held = [e for e in truth_edges(truth, holdout) if e["joint"] == joint]
        training = [e for e in truth_edges(truth, train) if e["joint"] == joint]
        observed = [r for r in releases if r["joint"] == joint]
        if not training or not held:
            raise ValueError(f"{joint} 缺少合成动作")
        if any((e["applied_board_ns"] - e["issued_board_ns"]) / 1e6 != setting["delay_ms"] for e in held + training):
            raise ValueError(f"{joint} 输入设定与生效时刻不一致")
        count, before, after = pair_statistics(observed)
        if (int(summary["release_count"]) != len(observed) or int(summary["paired_release_count"]) != count
                or number(summary["delay_ms"]) != param["delay_ms"] or summary["fit_status"] != diag["status"]):
            raise ValueError(f"{joint} 明细、逐轴汇总与参数不一致")
        for m, result in zip(MODELS, (before, after)):
            value = number(summary[m + "_paired_delay_mae_ms"])
            if (value is None) != (result is None) or (value is not None and not math.isclose(result, value)):
                raise ValueError(f"{joint} {m} 配对 MAE 与汇总不一致")
        delay = setting["delay_ms"]
        named = repeats(held, measured)
        row = dict(joint=joint, set_delay_ms=delay, fit_effective_delay_ms=param["delay_ms"],
                   fit_minus_set_ms=param["delay_ms"] - delay, fit_status=diag["status"],
                   best_trial_delay_ms=diag.get("best_delay_ms"),
                   delay_sensitivity_rms=(diag.get("sensitivity_rms") or [None, None])[0],
                   damping_sensitivity_rms=(diag.get("sensitivity_rms") or [None, None])[1],
                   sensitivity_cosine=diag.get("sensitivity_cosine"),
                   delay_grid="粗网格" if delay in grid else "邻点中值" if delay in midpoints else "候选外",
                   set_extra_damping_nm_s_rad=setting["extra_damping_nm_s_rad"],
                   fit_extra_damping_nm_s_rad=param["extra_damping_nm_s_rad"],
                   train_pulses=len({e["segment"] for e in training}), train_fit_used=len(diag["used_releases"]),
                   train_fit_events=" ".join(item["window"] for item in diag["used_releases"]),
                   heldout_pulses=len(named), heldout_declared_edges=len(held), heldout_reported_edges=len(observed),
                   heldout_repeats=" · ".join(named), paired_release_count=count,
                   factory_paired_delay_mae_ms=before, calibrated_paired_delay_mae_ms=after)
        for t in TRACES:
            row[t + "_estimated"] = int(summary[t + "_estimated"])
            row[t + "_unmeasurable"] = int(summary[t + "_unmeasurable"])
            row[t + "_status_counts"] = summary[t + "_status_counts"]
            for f in ("delay", "lower", "upper"):
                key = f"{t}_{f}_median_ms"
                row[key] = number(summary[key])
        for m in MODELS:
            for f in ("q_rmse_rad", "dq_rmse_rad_s", "tau_rmse_reported_vs_model_nm"):
                row[m + "_" + f] = number(summary[m + "_" + f])
        rows.append(row)
    return rows, (truth, report, profile, train, holdout, releases)


def table(headers, body):
    return ["| " + " | ".join(map(str, cells)) + " |" for cells in
            (headers, ["---"] * len(headers), *body)]


def status_note(rows, metric):
    before = "factory_" + metric
    after = "calibrated_" + metric
    comparable = [r for r in rows if r[before] is not None and r[after] is not None]
    worse = [r["joint"] for r in comparable if r[after] > r[before]]
    better = sum(r[after] < r[before] for r in comparable)
    return (f"{better} 轴下降，{len(comparable) - better - len(worse)} 轴持平，{len(worse)} 轴上升"
            + (f"（{'、'.join(worse)}）" if worse else "") + f"，{len(rows) - len(comparable)} 轴缺少配对值")


def markdown(rows, data, base):
    truth, report, profile, train, holdout, releases = data
    n, before, after = pair_statistics(releases)
    edge_phase = {(e["joint"], e["issued_board_ns"]): e["phase"] for e in truth_edges(truth, holdout)}
    phase_table = []
    for phase, label in (("on", "接通"), ("off", "撤销")):
        items = [r for r in releases if edge_phase[r["joint"], int(r["command_ns"])] == phase]
        count, b, a = pair_statistics(items)
        eligible = sum(r["real_status"] == "estimated" for r in items)
        phase_table.append([label, len(items), eligible, count, fmt(b), fmt(a)])
    fit_counts = Counter(r["fit_status"] for r in rows)
    off_grid = [r["joint"] for r in rows if r["delay_grid"] == "候选外"]
    exact = sum(r["fit_minus_set_ms"] == 0 for r in rows)
    fitted = [r for r in rows if r["fit_status"] == "fitted"]
    deviations = Counter(abs(r["fit_minus_set_ms"]) for r in fitted)
    fitted_note = "，".join(f"{n} 轴误差为 {fmt(value)} ms" for value, n in sorted(deviations.items()))
    weak_drag = [r for r in rows if r["fit_status"] == "unidentifiable"
                 and r["damping_sensitivity_rms"] is not None and r["damping_sensitivity_rms"] < 0.1]
    retained = ""
    if weak_drag:
        values = [r["damping_sensitivity_rms"] for r in weak_drag]
        names = "、".join(r["joint"] for r in weak_drag)
        retained = (f"{names} 的阻尼灵敏度 RMS 为 {min(values):.4f}–{max(values):.4f}，"
                    "均低于拟合器的 0.1 门槛。延迟与阻尼须同时可辨识，这些轴保留原厂参数。")
    lines = ["# P30W 16 轴合成动作验证", "",
             f"设备模型为 {report['device']}。留出场次安排 {len(rows)} 轴，共 {sum(r['heldout_pulses'] for r in rows)} "
             f"次独立脉冲，提取 {len(releases)} 个指令边沿，其中 {n} 个边沿三条轨迹均可在同一通道配对。"
             + (f"按这些边沿汇总，首次越阈延迟 MAE 从 {fmt(before)} ms 变为 {fmt(after)} ms。" if n
                else "无可比边沿，整体首次越阈延迟 MAE 留空。"), "",
             f"冻结生效延迟与预设输入延迟完全相符的有 {exact}/{len(rows)} 轴。"
             + (f"在已采用拟合参数的 {len(fitted)} 轴中，{fitted_note}。" if fitted else "")
             + retained
             + "拟合状态为 " + "、".join(f"`{k}` {v} 轴" for k, v in sorted(fit_counts.items())) + "。", "",
             "## 输入来源与留出方式", "",
             f"数据来自 MuJoCo {truth['mujoco_version']} 独立生成的合成报文。"
             "原厂模型使用默认参数，标定模型使用训练后冻结的有效输入延迟与附加黏性阻尼。"
             f"动力学积分步长 {truth['kernel_step_ms']} ms。每段从浮动基座仰卧地面开始，在重力下稳定 "
             f"{truth['settling_ms'] / 1000:g} s 后记录。两场分别改变姿态、正负脉冲顺序和力矩幅值，"
             f"每次仅一个轴的前馈力矩变化，接通和撤销相隔 {truth['pulse_off_ms']-truth['pulse_on_ms']} ms。"
             "报告中的“合成反馈”指生成器写入报文的关节反馈。", "",
             *table(["用途", "场次 ID", "原始目录", "动作段", "提取事件"],
                    [[label, s["id"], f"`fixtures/{Path(s['origin']).name}`", len({e["segment"] for e in truth_edges(truth, s)}), s["events"]]
                     for label, s in (("训练", train), ("留出", holdout))]), "",
             f"两场原始数据流的 SHA-256 分别为 `{train['raw_stream_sha256']}` 和 `{holdout['raw_stream_sha256']}`。"
             f"仅训练场次进入拟合。冻结参数复算相同留出场次，参数、逐边沿记录、逐轴表和报告 JSON 均逐字节一致。"
             f"参数文件指纹为 `{profile['profile_sha256']}`。", "",
             "## 设定、拟合和留出反馈延迟", "",
             "单位均为 ms。设定是生成器从 MIT 发布到输入生效的间隔。“拟合”是冻结后实际用于回放的有效延迟，偏差 = 拟合 − 设定，正值表示模型输入生效更晚。"
             "合成反馈、原厂和标定三列是从发布到首次同向越阈的时间，取连续三个样本中的第一个。"
             "各列列出可测起点的中位数，[下界, 上界] 分别为相邻反馈样本边界的中位数。", ""]
    def timing(r, t):
        if r[t + "_delay_median_ms"] is None:
            return "—"
        return (f"{fmt(r[t + '_delay_median_ms'])} [{fmt(r[t + '_lower_median_ms'])}, "
                f"{fmt(r[t + '_upper_median_ms'])}]")
    lines += table(["关节", "设定", "拟合", "偏差", "候选", "合成反馈 [下, 上]", "原厂 [下, 上]", "标定 [下, 上]"],
                   [[r["joint"], fmt(r["set_delay_ms"]), fmt(r["fit_effective_delay_ms"]), fmt(r["fit_minus_set_ms"]),
                     r["delay_grid"], *(timing(r, t) for t in TRACES)] for r in rows])
    grid = profile["diagnostics"]["delay_grid_ms"]
    lines += ["", f"粗网格为 {', '.join(map(str, grid))} ms。拟合器在最优粗网格点附近细分一次。"
              "“邻点中值”表示可能进入局部候选的相邻粗网格中点。"
              + (f" {len(off_grid)} 轴的预设延迟处于全部可能候选之外（{'、'.join(off_grid)}）。" if off_grid else " 各轴设定均落在可能候选内。"),
              "", "## 逐轴误差与可测数", "",
              "可测数按合成反馈 / 原厂 / 标定列出。“配对”只计同一场次、同一关节、同一发布边沿且三条轨迹选中同一 q 或 dq 通道的记录。"
              "延迟 MAE 是这些记录上 |模型越阈时间 − 合成反馈越阈时间| 的平均。各列均按原厂 → 标定排列。"
              "无可配对记录时显示破折号，CSV 对应字段留空。", ""]
    def change(r, field):
        return f"{fmt(r['factory_' + field])} → {fmt(r['calibrated_' + field])}"
    lines += table(["关节", "状态", "可测数", "配对 / 边沿", "延迟 MAE (ms)", "q RMSE (rad)", "dq RMSE (rad/s)"],
                   [[r["joint"], r["fit_status"], "/".join(str(r[t + "_estimated"]) for t in TRACES),
                     f"{r['paired_release_count']}/{r['heldout_reported_edges']}",
                     *(change(r, f) for f in ("paired_delay_mae_ms", "q_rmse_rad", "dq_rmse_rad_s"))] for r in rows])
    lines += ["", *table(["边沿方向", "提取数", "合成反馈可测数", "同通道配对数", "原厂 MAE (ms)", "标定 MAE (ms)"], phase_table)]
    lines += ["", f"- 配对延迟 MAE 有 {status_note(rows, 'paired_delay_mae_ms')}。",
              f"- 位置 RMSE 有 {status_note(rows, 'q_rmse_rad')}。",
              f"- 速度 RMSE 有 {status_note(rows, 'dq_rmse_rad_s')}。", "",
              "位置和速度 RMSE 汇总该轴在所有已评分留出窗口中的原生反馈样本，包括其他轴单独受激时的响应。"
              f"原厂 / 标定共评分 {report['window_counts']['factory_scored']}/{report['window_counts']['calibrated_scored']} 个窗口。"
              "报告力矩对模型力矩的 RMSE 另列于 CSV。其他轴参数的变化可能经整机耦合影响保留原厂值轴的轨迹 RMSE。此实验验证指定合成姿态、支撑、单轴扭矩脉冲及其耦合响应。"
              "实体电机、电控链路延迟、负载变化和行走接地工况仍需独立实测。", "",
              "## 重复动作与未计入的边沿", "",
              "每次脉冲以独立动作段编号命名，括号内为指令力矩及接通/撤销两个留出事件 ID。"
              "“训练已用”列计入拟合的训练起点。`preexisting_motion` 表示边沿前已有运动，难以将越阈归因于本次指令。未计入配对的原因按轨迹列出。三条轨迹均可测但通道不同的情况另计。", ""]
    details = []
    for r in rows:
        omitted = []
        for t in TRACES:
            counts = json.loads(r[t + "_status_counts"])
            omitted += [f"{LABELS[t]} {k} ×{v}" for k, v in counts.items() if k != "estimated"]
        mismatch = sum(all(v[t + "_status"] == "estimated" for t in TRACES)
                       and len({v[t + "_channel"] for t in TRACES}) > 1
                       for v in releases if v["joint"] == r["joint"])
        if mismatch:
            omitted.append(f"通道分歧 ×{mismatch}")
        missing = r["heldout_declared_edges"] - r["heldout_reported_edges"]
        if missing:
            omitted.append(f"设定边沿未提取 ×{missing}")
        details.append([r["joint"], f"{r['train_fit_used']}", r["heldout_repeats"], "、".join(omitted) or "均计入"])
    lines += table(["关节", "训练已用起点", "留出段（脉冲力矩，接通/撤销事件）", "未配对原因"], details)
    script = Path(__file__).resolve()
    command = "python3 report16.py" if base.resolve() == BASE else f"python3 {shlex.quote(str(script))} ."
    lines += ["", "数据与复算入口见 [设定清单](fixtures/truth.json)、[原始报文边沿核验](原始报文核验.json)、[场次来源](验证/split.json)、"
              "[训练参数与使用的起点](验证/profile.json)、[逐边沿记录](验证/releases.csv)、"
              "[原始动力学汇总](验证/report.json)、[冻结复算](冻结复算/report.json) 和 [逐轴验证 CSV](逐轴验证.csv)。",
              "", "![16 轴设定与拟合延迟、留出响应延迟误差](逐轴延迟.png)", "",
              f"在本目录运行 `{command}` 可从上述输入重建 Markdown 与 CSV。", ""]
    return "\n".join(lines)


def write(base):
    rows, data = prepare(base)
    md = markdown(rows, data, base)
    with (base / "逐轴验证.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (base / "逐轴验证.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=BASE, help="包含 fixtures、验证和冻结复算的证据目录")
    write(parser.parse_args().root.resolve())
