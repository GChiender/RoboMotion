"""Independent, non-training checks for the P30W simulation report."""

import csv
from itertools import combinations
import math
import json
import sys
import numpy as np
from core_v01 import real
from core_v01.controller import TRACK, SIDE, WHEEL_RADIUS
from core_v01.__main__ import simulate, experiment
from core_v03 import braking, phase_feedback, settling
from signals import (
    HERE,
    PAIRS,
    NAMES,
    digest,
    need,
    recording,
    summarize,
    windows,
    grid,
)
from validation import read, write, table, utc
from gate import qualify
import native
import recheck
import brake
import slow_check
import low_grid
import rhythm
import final_check
import settle_check as sc

OUT = HERE / "release"
LABELS = [a for k in PAIRS.values() for a in k.split("-")]
TEST = ("hz_diff", "relative_deg", "wheel_mae_mean", "wheel", "leg")
VERSIONS = ("v02", "v03", "v031", "v035")


def evidence(path, fs):
    for file, sha in fs.items():
        need(digest(path / file) == sha, "changed " + str(path / file))
    return len(fs)


def pair_angles(p):
    need(len(p) == 12 and np.isfinite(p).all(), "incomplete phase")
    return [
        (i, j, float((p[i] - p[j] + 180.0) % 360.0 - 180.0))
        for i, j in combinations(range(12), 2)
    ]


def compare_native(old, new):
    need(
        all([r["label"] for r in group] == LABELS for group in (old, new)),
        "wrong raw windows",
    )
    errors = []
    for a, b in zip(old, new, strict=True):
        need(
            all(a[k] == b[k] for k in ("states", "imu", "targets", "feedback_hz")),
            "wrong raw streams",
        )
        for k in TEST:
            if not (0 <= b[k] < a[k] and math.isfinite(a[k])):
                errors.append(b["label"] + "." + k)
    return errors


class OnlyGuard(settling.Controller):
    def _slow(self, *args):
        braking.Controller._slow(self, *args)
        if self.slow_mix == 1.0 and self.spin_mix == 1.0:
            self.armed = True


class LateGuard(settling.Controller, phase_feedback.Controller):
    def _slow(self, *args):
        phase_feedback.Controller._slow(self, *args)
        if self.slow_mix == 1.0 and self.spin_mix == 1.0:
            self.armed = True


def stop_guard():
    """Re-run just the observed failing inputs with only the hip projection added."""
    meta = read(sc.STOPS / "index.json")
    jobs = [
        (
            "v032",
            n,
            sc.STOPS / f"base_-0.18_{n}.npz",
            OnlyGuard,
            meta["files"][f"base_-0.18_{n}.npz"],
        )
        for n in range(308, 311)
    ]
    p = final_check.LOW
    jobs.append(
        (
            "v034",
            250,
            p / "new_-0.18_5.npz",
            LateGuard,
            read(p / "index.json")["files"]["new_-0.18_5.npz"],
        )
    )
    out = []
    for stage, n, path, control, sha in jobs:
        a = real.checked(path, sha)
        ctl = control()
        b = simulate(*experiment("custom", (0.0, 0.0, -0.18), n * 0.02), controller=ctl)
        for k in ("command", "accepted", "t_ns", "axes", "mode"):
            np.testing.assert_array_equal(a[k], b[k])
        i = int(np.flatnonzero(a["saturation"][:, 2])[0])
        for k in ("mit", "velocity", "base", "q", "dq"):
            np.testing.assert_array_equal(a[k][:i], b[k][:i])
        # After the first changed pose, the wheels see a different feedback
        # error. Check the original V01 stand law on each observed gyro.
        np.testing.assert_array_equal(a["mit"][:, :, 2:], b["mit"][:, :, 2:])
        np.testing.assert_array_equal(a["mit"][:, :12, 1], b["mit"][:, :12, 1])
        np.testing.assert_array_equal(a["mit"][:, 4:, 0], b["mit"][:, 4:, 0])
        np.testing.assert_array_equal(
            a["mit"][: i + 1, 12:, 1], b["mit"][: i + 1, 12:, 1]
        )
        for v in (a, b):
            goal = (
                0.4 * v["observation"][i:, 2:3] * SIDE * TRACK * (4 / 3) / WHEEL_RADIUS
            )
            np.testing.assert_allclose(
                v["mit"][i:, 12:, 1],
                np.clip(goal, -15.0, 15.0),
                atol=1.0e-12,
                rtol=1.0e-12,
            )
        out.append(
            dict(
                base=stage,
                w=-0.18,
                n=n,
                first=i,
                before=int(a["saturation"][-1].sum()),
                after=int(b["saturation"][-1].sum()),
                hits=int(ctl.hip_touched.sum()),
                subsequent_wheel_max=float(
                    abs(a["mit"][:, 12:, 1] - b["mit"][:, 12:, 1]).max()
                ),
                max_adjustment=ctl.max_adjustment,
                before_target=float(a["mit"][i, 2, 0]),
                after_target=float(b["mit"][i, 2, 0]),
                position=float(b["q"][i, 2]),
                speed=float(np.linalg.norm(b["post_final_qvel"][:3])),
                rate=float(np.linalg.norm(b["post_final_qvel"][3:6])),
            )
        )
    return out


def compute_reference():
    """Read-only. Verify all saved analytic preflights without calling any trainer."""
    from types import FunctionType
    from g04 import experiment as g, report

    scores, rows = report.compare()
    need(
        scores["gate"]["eligible"] is False and scores["gate"]["end"] == "halted",
        "G04 status",
    )
    need(
        json.loads(json.dumps(scores)) == read(report.OUTPUT / "scores.json")
        and len(rows) == 56,
        "G04 comparison changed",
    )
    evidence(report.OUTPUT, read(report.OUTPUT / "hashes.json"))
    preflight = read(g.PREFLIGHT / "receipt.json")
    evidence(g.PREFLIGHT, preflight["hashes"])
    checks = []
    for model, cls in [("v032", braking.Controller), ("v035", settling.Controller)]:
        direct = FunctionType(g.direct.__code__, {**vars(g), "Controller": cls})
        for key, cmd in [("six", g.g2.p.COMMANDS), ("eight", g.g2.RESERVED)]:
            obj = g.read(g.PREFLIGHT / (key + ".pt"))
            direct(obj["data"], obj["end_pose"], cmd)
            checks.append(dict(model=model, suite=key, commands=len(cmd), exact=True))
    return dict(
        preflight=checks, step=scores["step"], gate=scores["gate"], stop=scores["stop"]
    )


def suite(folder):
    fields = {}
    for k, expected in [
        ("changes", 24),
        ("speeds", 112),
        ("pauses", 576),
        ("spins", 1152),
    ]:
        z = folder / k
        y = read(z / "summary.json")
        evidence(z, y["files"])
        rows = read(z / "rows.json")
        bad = [
            i
            for i, r in enumerate(rows)
            if "error" in r
            or "fail" in r
            or r["clips"]
            or not r.get("ok", True)
            or r.get("speed", 0) >= 0.03
            or r.get("rate", 0) >= 0.06
            or r.get("stop", [0, 0])[0] >= 0.03
            or r.get("stop", [0, 0])[1] >= 0.06
        ]
        need(len(rows) == expected == y["n"] and bad == y["issues"], "incomplete " + k)
        if k == "spins":
            for name in ("previous", "next"):
                items = [r for r in rows if r["variant"] == name]
                need(
                    len(items)
                    == 576
                    == len({(r["shape"], r["w"], r["n"]) for r in items}),
                    "missing spin",
                )
                need(all(r["ok"] for r in items) or name == "previous", "spin failure")
                fields["spin_" + name] = dict(
                    count=len(items),
                    failed=sum(not i["ok"] for i in items),
                    clips=sum(i["clips"] for i in items),
                    wheel_limit=sum(i["speed_hits"] for i in items),
                    max_xy=max(i["xy"] for i in items),
                )
            continue
        if folder != final_check.ROOT:
            need(not bad, "unexpected " + k)
        fields[k] = dict(n=len(rows), bad=bad)
    for name, file in recheck.STAGES.items():
        z = folder / name
        meta = read(z / "summary.json")
        with (z / file).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        need(
            meta["n"] == len(rows) == (340 if name == "rooms" else 72)
            and not meta["issues"]
            and meta["sha256"] == digest(z / file),
            "assembly checks",
        )
        fields[name] = meta
        if name == "rooms":
            need(
                len({(r["site"], r["action"]) for r in rows}) == 340
                and len({r["site"] for r in rows}) == 34,
                "repeated layout",
            )
            evidence(
                z, {r["site"] + "_" + r["action"] + ".npz": r["sha256"] for r in rows}
            )
            need(
                all(
                    r["result"] == "stopped"
                    and int(r["clipped_axis_steps"]) == 0
                    and not r["contact"]
                    for r in rows
                ),
                "case",
            )
        identical = digest(z / file) == digest(recheck.OUT / name / file)
        fields[name]["equal_v031"] = identical
        need(identical, "legacy motion changed")
    return fields


def low_stats(rows, stage):
    group = [r for r in rows if r["model"] == stage]
    need(len(group) == 78 == len({(r["w"], r["seconds"]) for r in group}), "low matrix")
    summary = dict(
        n=len(group),
        issues=[(x["w"], x["seconds"]) for x in group if not x["ok"]],
        under_half=[(x["w"], x["seconds"]) for x in group if not x["reached_half"]],
        clips=sum(x["clips"] for x in group),
        wheel_limits=sum(x["wheel_hits"] for x in group),
    )
    for col in ("xy", "peak_tilt", "gyro_rmse"):
        worst = max(group, key=lambda x: x[col])
        summary[col] = dict(
            average=float(np.mean([r[col] for r in group])),
            worst=worst[col],
            w=worst["w"],
            sec=worst["seconds"],
        )
    return summary


def slow_checks():
    need(rhythm.verify() == 14, "low ablation")
    filt = HERE / "development/filter01"
    evidence(filt, read(filt / "index.json")["files"])

    def ordered(rows, stage):
        return sorted(
            [r for r in rows if r["model"] == stage],
            key=lambda r: (r["w"], r["seconds"]),
        )

    need(slow_check.verify() == 12, "missing C")
    original = low_grid.verify(HERE / "development/slow01")
    v34 = final_check.low().verify(final_check.LOW)
    v35 = sc.config().low().verify(sc.LOW)
    need(
        ordered(original, "old") == ordered(v34, "old") == ordered(v35, "old"),
        "low control run drift",
    )
    variants = {
        "v032": (v35, "old"),
        "v033": (original, "new"),
        "v034": (v34, "new"),
        "v035": (v35, "new"),
    }
    metrics = {k: low_stats(*e) for k, e in variants.items()}
    need(
        not metrics["v035"]["issues"]
        and all(
            metrics["v035"][k]["average"] <= metrics["v032"][k]["average"]
            for k in ("xy", "gyro_rmse")
        ),
        "low regression",
    )
    rows = []
    for k, (g, stage) in variants.items():
        for r in ordered(g, stage):
            rows.append(
                dict(
                    version=k,
                    **{
                        a: b
                        for a, b in r.items()
                        if a not in ("model", "trace", "spectral")
                    },
                    **{
                        ("steady_rate" if field == "speed" else field): r.get(
                            "spectral", {}
                        ).get(field)
                        for field in (
                            "measured",
                            "primary",
                            "alternating",
                            "period",
                            "twice",
                            "speed",
                            "ripple",
                        )
                    },
                )
            )
    for w in (0.18, -0.18):
        m = {r["version"]: r for r in rows if r["w"] == w and r["seconds"] == 18}
        for k in ("alternating", "period", "ripple"):
            need(0.0 <= m["v035"][k] < m["v032"][k], "oscillation " + k)
    c = read(HERE / "slow/results.json")
    for folder in (HERE / "development/slow01", final_check.LOW, sc.LOW):
        c += read(folder / "aborted/scores.json")
    need(len(c) == 24 and all(r["status"] == "aborted" for r in c), "C label")
    evidence(sc.STOPS, read(sc.STOPS / "index.json")["files"])
    need(
        sc.config().high().hashes() == read(sc.STOPS / "start.json")["code"],
        "stop code",
    )
    trials = read(sc.STOPS / "rows.json")
    stops = {}
    for k in sc.MODEL:
        g = [r for r in trials if r["model"] == k]
        need(len(g) == 332 == len({(r["w"], r["n"]) for r in g}), "stop cases")
        stops[k] = dict(
            n=len(g),
            failed=sum(not r["ok"] for r in g),
            adjusted=sum(r["changed"] > 0 for r in g),
            clips=sum(r["clips"] for r in g),
            max_xy=max(r["xy"] for r in g),
        )
    need(stops["both"]["failed"] == 0, "slow saturation")
    return metrics, stops, rows, c


def candidate(key, root=sc.ROOT):
    p = root / "pairs"
    name = "candidate_" + key
    info = read(p / "pairs.json")[name]
    return real.checked(p / (name + ".npz"), info["trace"])


def check_replays():
    need(not native.verify(), "native initial")
    brake.verify()
    final_check.high().check(final_check.ROOT)
    sc.config().high().check(sc.ROOT)
    ref = [
        r for r in read(HERE / "development/sw04/switch.json") if r["stage"] == "full"
    ]
    need(
        ref == read(HERE / "continuity/coverage/switch.json") and len(ref) == 24,
        "legacy transitions",
    )
    checks = {}
    for label, root in [
        ("v032", final_check.PARENT),
        ("v034", final_check.ROOT),
        ("v035", sc.ROOT),
    ]:
        checks[label] = suite(root)
    probes = []
    for key in PAIRS:
        rows = read(HERE / "braking" / key / "rows.json")
        probes.extend(rows)
        for root in [final_check.PARENT, final_check.ROOT, sc.ROOT]:
            common = read(root / "pairs/pairs.json")["candidate_" + key]
            need(
                not common["issues"]
                and common["score"]
                == read(HERE / "braking" / key / "pairs.json")["both_" + key]["score"],
                "release ablation mismatch",
            )
            for k, v in candidate(key, root).items():
                np.testing.assert_array_equal(v, candidate(key)[k])
        after = [
            r
            for r in read(sc.ROOT / "pairs/rows.json")
            if r["label"] in PAIRS[key].split("-")
        ]
        need(
            after
            == [{**r, "variant": "candidate"} for r in rows if r["variant"] == "both"],
            "counterfactual rows",
        )

    def select(variant):
        return [r for r in probes if r["variant"] == variant]

    src, dest = select("ref"), select("both")
    need(
        len(src) == len(dest) == 4
        and all(
            not y["speed_hits"] and y["wheel_fb"] <= x["wheel_fb"]
            for x, y in zip(src, dest, strict=True)
        ),
        "wheel braking",
    )
    need(
        max(abs(r["after_error"]) for r in dest)
        <= max(abs(r["after_error"]) for r in src),
        "yaw increment",
    )
    return checks, probes


def frequency_row(version, label, w):
    a = int(np.argmax(w["axes"][:12]))
    b = 12 + int(np.argmax(w["axes"][12:]))
    return dict(
        window=label,
        version=version,
        n=w["n"],
        measured_hz=w["hz_real"],
        simulated_hz=w["hz"],
        hz_diff=w["hz_diff"],
        relative_deg=w["phase"]["relative_deg"],
        absolute_deg=w["phase"]["absolute_deg"],
        command_phase_deg=w["cmd_phase"]["relative_deg"],
        equivalent_phase_deg=w["equivalent_phase"]["relative_deg"],
        target_hz_real=w["target_hz_real"],
        target_hz=w["target_hz"],
        wheel_mae_mean=w["wheel_mae_mean"],
        wheel_cmd_rmse=w["wheel_cmd_rmse"],
        wheel=w["wheel"],
        leg=w["leg"],
        worst_leg_axis=NAMES[a],
        worst_leg_rad=w["leg_worst"],
        worst_wheel_axis=NAMES[b],
        worst_wheel_rad_s=w["wheel_worst"],
        actual_rate=w["yaw_real"],
        sim_rate=w["mean_wz"],
        gyro_z_rmse=w["rate_rmse"][2],
        actual_rate_std=w["ripple_real"],
        sim_rate_std=w["ripple"],
    )


def by_axis(version, label, w, actual, sim):
    ctx = dict(window=label, version=version)
    rows = []
    for j, name in enumerate(NAMES):
        rows.append(
            dict(
                **ctx,
                axis=name,
                quantity="q_rad" if j < 12 else "dq_rad_s",
                measured_state_mean=float(actual[:, j].mean()),
                sim_state_mean=float(sim[:, j].mean()),
                feedback_rmse=w["axes"][j],
                measured_cmd_mean=w["actual_cmd_mean"][j],
                sim_cmd_mean=w["cmd_mean"][j],
                cmd_rmse=w["target_axes"][j],
                measured_amplitude=w["phase"]["actual_amp"][j] if j < 12 else None,
                simulated_amplitude=w["phase"]["sim_amp"][j] if j < 12 else None,
                **{
                    k + "_deg": w[k]["phase_deg"][j] if j < 12 else None
                    for k in ("phase", "cmd_phase", "equivalent_phase")
                },
            )
        )
    pairs = []
    for i, j, q in pair_angles(w["phase"]["phase_deg"]):
        pairs.append(
            dict(
                **ctx,
                axis_1=NAMES[i],
                axis_2=NAMES[j],
                phase_error_deg=q,
                absolute_error_deg=abs(q),
            )
        )
    need(
        abs(
            np.mean([r["absolute_error_deg"] for r in pairs])
            - w["phase"]["relative_deg"]
        )
        < 1.0e-10,
        "wrong phase",
    )
    return rows, pairs


def native_replay():
    m = recheck.private("native")
    m.VERSIONS = {"v035": settling.Controller}
    m.stored = lambda version, key: candidate(key)
    rows = read(HERE / "native/windows.json")
    yaw = read(HERE / "native/yaw.json")
    for key in PAIRS:
        _, stats, pieces, _ = m.evaluate(("v035", key))
        rows.extend(stats)
        yaw.extend(pieces)
    bad = compare_native(
        [z for z in rows if z["version"] == "v02"],
        [z for z in rows if z["version"] == "v035"],
    )
    need(not bad, "native differences " + str(bad))
    return rows, yaw


def remeasure():
    perf = []
    axes = []
    pairs = []
    trips = []
    traces = {}
    direct = {}
    for key, labels in PAIRS.items():
        d = recording(key)
        direct[key] = dict(
            t=(d["board_ns"] - d["board_ns"][0]) * 1.0e-9,
            gyro=d["imu"][:, 5],
            degrees=np.degrees(d["measured_yaw_rad"]),
            command=d["u"][:, 2],
            edges=(d["edges_ns"] - d["board_ns"][0]) * 1.0e-9,
        )
        v31 = read(HERE / "continuity/turns" / (labels + ".json"))
        for version in VERSIONS:
            v = candidate(key) if version == "v035" else native.stored(version, key)
            score = summarize(d, v)
            if version == "v035":
                z = read(sc.ROOT / "pairs/pairs.json")["candidate_" + key]
                need(
                    z["score"] == score and not qualify(v31["version02"], score),
                    "wrong metrics",
                )
                need(
                    score["yaw_rmse_deg"] <= v31["version031"]["yaw_rmse_deg"],
                    "braking regression",
                )
            else:
                need(
                    score == v31["version" + version[1:]], "analytical drift " + version
                )
            trips.append(
                dict(
                    pair=labels,
                    version=version,
                    **{
                        k: score[k]
                        for k in (
                            "peak_xy",
                            "end_speed",
                            "end_rate",
                            "yaw_rmse_deg",
                            "yaw_peak_delta_deg",
                            "yaw_last_half_delta_deg",
                            "tilt_rmse_deg",
                            "tilt_peak_deg",
                            "clips",
                            "stable_proxy",
                        )
                    },
                    **{
                        "gyro_" + a: v
                        for a, v in zip(
                            "xyz", score["gyro_xyz_rmse_rad_s"], strict=True
                        )
                    },
                )
            )
            direct[key][version + "_yaw"] = np.degrees(v["yaw"] - v["yaw"][0])
            direct[key][version + "_gyro"] = v["velocity"][:, 5]
            for label, w, (t, mask) in zip(
                labels.split("-"), score["windows"], windows(d), strict=True
            ):
                perf.append(frequency_row(version, label, w))
                target = grid(d["target"][mask])
                actual = grid(d["state"][mask])
                sim = np.c_[v["q"][mask, :12], v["dq"][mask, 12:]]
                a, b = by_axis(version, label, w, actual, sim)
                axes.extend(a)
                pairs.extend(b)
                traces.setdefault(label, dict(t=t, real=actual, mit=target))
                traces[label][version] = sim
                traces[label][version + "_mit"] = grid(v["mit"][mask])
    need(len(perf) == 16 and len(axes) == 256 and len(pairs) == 1056, "wrong count")
    return perf, axes, pairs, trips, traces, direct


def ablations():
    dev = HERE / "development/d25"
    evidence(dev, read(dev / "finished.json")["hashes"])
    return [
        frequency_row(stage, label, w)
        for stage in ("old", "clock", "wheel_only", "leg_only", "no_drift", "full")
        for label, w in zip(LABELS, read(dev / (stage + ".json"))["windows"])
    ]


def manifest():
    recorded = [
        HERE / "assess.py",
        HERE / "test_assess.py",
        HERE / "g04/comparison/hashes.json",
        HERE / "g04/end.json",
        HERE / "g04/audit_final.json",
        HERE / "development/d25/finished.json",
        HERE / "open_loop/summary.json",
        HERE / "native/index.json",
        HERE / "braking/index.json",
        HERE / "continuity/result.json",
        HERE / "validation/result.json",
        HERE / "slow/index.json",
        sc.STOPS / "index.json",
        HERE / "development/rhythm01/end.json",
        HERE / "development/filter01/index.json",
    ]
    for root in (HERE / "development/slow01", final_check.LOW, sc.LOW):
        recorded.extend([root / "index.json", root / "aborted/index.json"])
    for root in (final_check.PARENT, final_check.ROOT, sc.ROOT):
        recorded.extend(
            [root / "run.json", root / "pairs/pairs.json", root / "pairs/rows.json"]
        )
        recorded.extend(
            root / sub / "summary.json"
            for sub in (
                "speeds",
                "changes",
                "pauses",
                "spins",
                "compatibility",
                "rooms",
            )
        )
    return {str(p.relative_to(HERE)): digest(p) for p in recorded}


def generate():
    entries = manifest()
    print("Verifying previous evidence", flush=True)
    trials, probes = check_replays()
    metrics, stops, low, c = slow_checks()
    guard = stop_guard()
    need(
        all(
            a["before"] > 0
            and a["after"] == 0
            and a["speed"] < 0.03
            and a["rate"] < 0.06
            for a in guard
        ),
        "hip projection",
    )
    print("Raw clocks and all axes", flush=True)
    comp, axes, pairs, trips, traces, direct = remeasure()
    ablated = ablations()
    dense, yaw = native_replay()
    print("Analytical preflights and per-command scores", flush=True)
    reference = compute_reference()
    need(manifest() == entries, "source changed")
    summary = dict(
        g04=reference,
        windows=comp,
        trips=trips,
        validation=trials,
        slow=metrics,
        stops=stops,
        ablation=guard,
        native=dense,
        robot_output=False,
        training_samples_after_G04=0,
    )
    summary["independent_hardware_validation"] = False
    OUT.mkdir(exist_ok=False)
    write(OUT / "report.json", summary)
    for name, rows in [
        ("四段转向", comp),
        ("逐轴对照", axes),
        ("腿轴相对相位", pairs),
        ("整段IMU与停车", trips),
        (
            "原始时钟复核",
            [
                {k: v for k, v in x.items() if k not in ("halves", "rmse_axes")}
                for x in dense
            ],
        ),
        ("偏航误差分段", yaw),
        ("转向消融", ablated),
        ("制动消融", probes),
        ("低速矩阵", low),
        ("慢转中止记录", c),
        ("停车约束复现", guard),
    ]:
        table(OUT / (name + ".csv"), rows)
    for prefix, groups in (("traces", traces), ("yaw", direct)):
        np.savez_compressed(
            OUT / (prefix + ".npz"),
            **{
                k + "_" + suffix: v
                for k, group in groups.items()
                for suffix, v in group.items()
            },
        )
    write(
        OUT / "index.json",
        dict(
            time=utc(), inputs=entries, files={p.name: digest(p) for p in OUT.iterdir()}
        ),
    )


def verify():
    proof = read(OUT / "index.json")
    need(proof["inputs"] == manifest(), "version drift")
    n = evidence(OUT, proof["files"])
    q = read(OUT / "report.json")
    need(not q["g04"]["gate"]["eligible"] and not q["robot_output"], "scope")
    need(
        len(q["windows"]) == 16 == len(q["native"]) and len(q["trips"]) == 8,
        "missing tables",
    )
    need(check_replays()[0] == q["validation"], "failed replay checks")
    need(compute_reference() == q["g04"], "preflight drift")
    need(
        remeasure()[0] == q["windows"] and native_replay()[0] == q["native"],
        "raw clocks",
    )
    a, b, _, _ = slow_checks()
    need(
        json.loads(json.dumps([a, b])) == [q["slow"], q["stops"]]
        and stop_guard() == q["ablation"],
        "slow audit",
    )
    print(
        "OK",
        n,
        "tables and source files",
        len(proof["inputs"]),
        "inputs",
        digest(OUT / "index.json"),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        generate()
    elif not sys.argv[1:]:
        verify()
    else:
        raise SystemExit("use --save once or no arguments to verify")
