"""Read only the verified G05 development summary. No robot, optimizer or evaluation split."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "verified/results"
DESIGN = ROOT.parent / "task_p30w_pre_g05/design.json"


def require(ok, field):
    if not ok:
        raise ValueError("复核失败，" + field)


def read_report():
    return json.loads((REPORT / "decision.json").read_text())


def assess(d):
    stage, pre = d["stage"], d["preflight"]
    for item in (stage, pre):
        require(
            item["allow_training"] is False
            and item["updates"] == item["ppo_samples"] == 0,
            "仅限仿真与预检",
        )
    require(
        not any(stage[f] for f in ("hardware_io", "holdout_read", "deployable")),
        "状态冲突",
    )
    design = DESIGN.read_bytes()
    require(sha256(design).hexdigest() == stage["protocol_sha256"], "协议摘要")
    m = json.loads(design)
    require(
        m["decision"] == "defer"
        and not m["training_authorized"]
        and not m["proposed"]["holdout"]["executed"],
        "协议变更",
    )
    p = m["proposed"]
    real = stage["independent_real"]
    require(
        real
        == dict(
            accepted_sessions=0,
            required_sessions=2,
            minimum_sequences_each=5,
            calibrated_external_pose=False,
        ),
        "实机状态与本次记录不一致",
    )
    require(
        set(stage["missing"])
        == {
            "independent_boot_calibration",
            "locked_second_boot",
            "calibrated_side_and_top_view",
            "independent_contact_evidence",
            "group_specific_release",
        },
        "缺项清单",
    )
    network = stage["fixtures"]
    require(
        network["shape"] == p["network"]
        and network["hard"] == p["sample_kl_hard"]
        and not any(
            network[k]
            for k in ("samples", "updates", "optimizer_created", "checkpoint_loaded")
        ),
        "算法接口",
    )
    n = p["rounds_max"] * p["profiles_per_round"]
    require(
        p["batch"] == p["profiles_per_round"] * p["slowdown_ticks"]
        and p["batch"] % p["minibatch"] == 0
        and p["max_updates"]
        == p["epochs"] * (p["batch"] // p["minibatch"]) * p["rounds_max"]
        and n * p["slowdown_ticks"]
        == stage["opportunities_per_mu"]
        == p["max_samples"],
        "组规模",
    )
    pairs = stage["zero_overlay"]
    require(
        set(pairs) == {str(mu) for mu in p["diagnostic_mu"]}
        and all(item["pairs"] == n for item in pairs.values()),
        "未覆盖三档摩擦",
    )
    s = d["stream"]
    count = n * len(pairs)
    require(
        count == s["episodes"] == pre["physical_identity_pairs"]
        and s["observed"] == count * p["slowdown_ticks"]
        and s["tail"] == count * p["zero_tail_ticks"]
        and s["ticks"] == sum(item["control_ticks"] for item in pairs.values())
        and not (s["prior_controlled"] or s["limited"]),
        "时序与零输入",
    )
    with (REPORT / "coverage.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    grid = {(r["scope"], r["metric"]): int(r["profiles"]) for r in rows}
    levels = ["nominal", "one_ms", "all"]
    require(len(grid) == len(rows) == 9, "可重复方向统计")
    strict = [grid[key, "strict"] for key in levels]
    require(
        n >= strict[0] >= strict[1] >= strict[2] >= 0
        and all(
            grid[k, metric] == d["intersection"]["results"][k][metric]["profiles"]
            for k in levels[1:]
            for metric in ("joint", "strict")
        ),
        "跨条件交集",
    )
    feedback = d["wheel_feedback"]
    both = [r for r in feedback["coverage"] if r["scope"] == "all"]
    require(
        len(both) == 2
        and all(
            r["cases"] == n and r["conditions"] == len(pairs) * feedback["conditions"]
            for r in both
        ),
        "闭环配对",
    )
    return dict(
        decision=m["decision"],
        training_authorized=False,
        deployable=False,
        hardware_io=False,
        holdout_read=False,
        new_samples=stage["ppo_samples"],
        committed_updates=stage["updates"],
        independent_boots=real["accepted_sessions"],
        required_boots=real["required_sessions"],
        sequences_each=real["minimum_sequences_each"],
        episodes=count,
        control_ticks=s["ticks"],
        slowdown_ticks=s["observed"],
        tail_ticks=s["tail"],
        diagnostic_above_two=sum(v["outside_two"] for v in pairs.values()),
        strict_actions=strict,
        profiles=n,
        joint_feedback_actions={r["law"]: r["joint"] for r in both},
        missing=stage["missing"],
        source=stage["protocol_sha256"],
    )


def add_timing(snapshot, folder=ROOT / "verified/brake_coverage"):
    """Cross-check an expanded report without changing the frozen nominal audit."""
    data = json.loads((folder / "decision.json").read_text())
    require(
        all(data[k] is False for k in ("training", "holdout_read", "hardware")),
        "检查范围",
    )
    with (folder / "profiles.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    n = snapshot["profiles"]
    m = data["conditions"]
    require(
        [int(x["case"]) for x in table] == list(range(n))
        and n == data["profiles"]
        and 3 * n == snapshot["episodes"] == data["nominal_trials"]
        and m == 24
        and n * m == data["trials"],
        "工况覆盖",
    )
    counts = [(int(x["nominal"]), int(x["outside"])) for x in table]
    require(
        all(0 <= a <= 3 and a <= b <= a + m - 3 for a, b in counts)
        and data["nominal_bad"]
        == snapshot["diagnostic_above_two"]
        == sum(a for a, b in counts)
        and data["nominal_pass"] == sum(a == 0 for a, b in counts)
        and data["at_stage"][-1] == data["above"] == sum(b for a, b in counts)
        and data["all_pass"] == sum(b == 0 for a, b in counts)
        and data["all_bad"] == sum(b == m for a, b in counts)
        and data["new_bad"] == data["nominal_pass"] - data["all_pass"],
        "名义与扩展时序",
    )
    stage_totals = [0, 0, 0]
    seen = set()
    hits = [[0, 0] for _ in table]
    with (ROOT / "verified/mid_times/profiles.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for v in csv.DictReader(f):
            i = int(v["case"])
            key = i, v["label"], v["mu"]
            require(
                0 <= i < n and key not in seen and table[i]["rate"] == v["rate"],
                "逐动作编号",
            )
            seen.add(key)
            for j, column in enumerate(("at_zero", "at100", "error")):
                angle = float(v[column])
                require(math.isfinite(angle), "非有限角度")
                stage_totals[j] += abs(angle) > 2
            if abs(float(v["error"])) > 2:
                hits[i][1] += 1
                hits[i][0] += v["label"] == "nominal"
    require(
        len(seen) == n * m
        and data["at_stage"] == stage_totals
        and counts == list(map(tuple, hits)),
        "回零到停稳分段",
    )
    for side, rate in (("left", "0.36"), ("right", "-0.36")):
        group = [counts[i] for i, x in enumerate(table) if x["rate"] == rate]
        require(
            len(group) == n // 2
            and data[side]
            == dict(
                profiles=len(group),
                above=sum(b for a, b in group),
                nominal_bad=sum(a for a, b in group),
                nominal_pass=sum(a == 0 for a, b in group),
                all_pass=sum(b == 0 for a, b in group),
                all_bad=sum(b == m for a, b in group),
                new_bad=sum(a == 0 and b > 0 for a, b in group),
            ),
            "左右转向",
        )
    for field in ("angle", "joint", "strict"):
        q = data[field]
        covered = [v for v in table if int(v[field])]
        require(
            q["covered"] == len(covered)
            and q["directions"] == sum(int(v[field]) for v in covered)
            and q["includes_failure"] == sum(int(v["outside"]) > 0 for v in covered)
            and q["fewer"] == sum(int(v[field + "_fewer"]) > 0 for v in covered)
            and q["recovered"]
            == sum(int(v[field + "_recovered"]) > 0 for v in covered),
            "方向统计",
        )
    require(data["strict"]["covered"] == snapshot["strict_actions"][-1], "交集大小")
    return dict(snapshot, timing=data)


def timing_lines(s):
    if "timing" not in s:
        return ()
    t = s["timing"]
    a, b, c = t["at_stage"]
    q = t["strict"]
    return (
        f"含名义时序在内共 {t['trials']:,} 条。回零、100 ms、停稳时超过 2° 的条数依次为 {a:,}、{b:,}、{c:,}。",
        f"{t['all_pass']}/{t['profiles']} 个动作在 {t['conditions']} 种条件下都满足 ±2°，{t['all_bad']} 个在每种条件下都超差。",
        f"严格改善的 {q['directions']} 种固定扰动中，{q['fewer']} 个动作的超差次数减少，{q['recovered']} 个动作从有超差变为全部达标。",
    )


def render(s):
    a, b, c = s["strict_actions"]
    return "\n".join(
        (
            "P30W · G05 训练前检查快照（2026-12-19 UTC）",
            f"仿真基线与零残差一致 {s['episodes']} 对，复查 {s['control_ticks']:,} 个控制拍，减速窗 {s['slowdown_ticks']:,} 拍。",
            f"名义时序的中速停车角超过 ±2° 的有 {s['diagnostic_above_two']}/{s['episodes']} 条。此处按原协议的局部降速窗计分。",
            f"同时改善角差、回报且三项峰值不变差的动作，名义时序 {a} 条，计入 1 ms 扰动 {b} 条，再计入 4 ms 扰动 {c}/{s['profiles']} 条。",
            *timing_lines(s),
            f"独立实机开机记录 {s['independent_boots']}/{s['required_boots']} 场，每场至少 {s['sequences_each']} 组。缺少标定侧视、转向俯视及独立接触证据。",
            "本轮不启动 G05。新增 PPO 样本 0，参数更新 0。未读取留出集，未接入真机。",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--json", action="store_true")
    flags = p.parse_args()
    try:
        s = add_timing(assess(read_report()))
        print(json.dumps(s, ensure_ascii=False) if flags.json else render(s))
    except (KeyError, IndexError, TypeError, OSError, ValueError) as exc:
        print("无法确认本次离线预检记录。", exc, file=sys.stderr)
        raise SystemExit(2)
