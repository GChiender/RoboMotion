"""Check research invariants and recompute published comparisons, never train."""

from pathlib import Path
from itertools import product
import json
import csv
import sys
import numpy as np

import design_check as design
from timeline import need, LABELS, NAMES

HERE = Path(__file__).resolve().parent
RESULT = HERE / "result"


def read(name, size):
    with (RESULT / name).open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    need(
        len(records) == size
        and all(None not in r and None not in r.values() for r in records),
        name,
    )
    return records


def archive(name):
    return json.loads((RESULT / name).read_text())


def array(rows, key):
    data = np.array([float(r[key]) for r in rows])
    need(np.isfinite(data).all(), key)
    return data


def one(rows, **keys):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    need(len(matches) == 1, keys)
    return matches[0]


def near(x, y, atol=1e-9):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def budget(d):
    need(d["stage"] == "G05_research_only" and d["decision"] == "defer", "status")
    need(
        all(
            d[k] is False for k in ("training_authorized", "hardware_io", "deployable")
        ),
        "authorization",
    )
    need(d["training_samples"] == d["optimizer_steps"] == 0, "no updates")
    p = d["proposed"]
    need(
        p["slowdown_ticks"] == 18
        and p["zero_tail_ticks"] == 75
        and p["terminal_median"] == 25,
        "horizon",
    )
    need(p["network"][0] == 5 * 53 + len(p["actor_input"]) - 1 == 271, "histories")
    need(p["batch"] == p["profiles_per_round"] * p["slowdown_ticks"] == 900, "batch")
    need(p["batch"] % p["minibatch"] == 0, "minibatch")
    samples = p["batch"] * p["rounds_max"]
    updates = samples * p["epochs"] // p["minibatch"]
    need(
        p["max_samples"] == samples == 3600
        and p["max_updates"] == updates == 72
        and p["fixed_checkpoint"] == updates // 2,
        "budget",
    )
    need(
        p["sample_kl_hard"] == 0.03 and p["adam_lr_bounds"] == [1e-5, 3e-4],
        "no KL changes",
    )
    return samples, updates


def partition(d):
    # Compare planned input identities only. No holdout simulation or result reads.
    h = d["proposed"]["holdout"]
    need(h["executed"] is False, "holdout marked open")

    def key(c, n, pre):
        return (
            c["rate"],
            c["history"],
            c["gap"],
            n,
            0 if c["history"] == "none" else pre,
        )

    plans = list(design.design())
    dev = {key(c, c["n"], 250) for c in plans}
    future = {
        key(c, c["n"] - 150 + h["minimum_target_ticks"], h["first_pulse_ticks"])
        for c in plans
    }
    need(
        len(dev) == len(future) == h["unique_profiles"] == 200 and not dev & future,
        "nonexclusive profiles",
    )
    return len(future)


def release():
    time = read("时间线.csv", 5)
    frames = read("松杆逐拍.csv", 155)
    need([t["event"] for t in time] == list(LABELS), "sequence order")
    need(
        [t["event"] for t in time if t["status"] == "incomplete"] == ["D06", "D07"],
        "coverage flags",
    )
    need(time[1]["measured_still_confirm_grid_ms"] == "not_seen", "D04 window")
    need(
        all(
            r["state_heart"] == "constant_zero" and r["target_heart_errors"] == "0"
            for r in time
        ),
        "heartbeat",
    )
    need(max(abs(array(time, "gyro_minus_imu_deg"))) < 0.009, "IMU")
    near(array(time, "shaped_zero_from_grid_ms"), 360)
    near(
        sum(
            array(time, k)
            for k in ("err_to_kd_deg", "err_kd_to_zero_deg", "err_zero_to_600_deg")
        ),
        array(time, "err_600_deg"),
    )
    near(array(time, "err_600_deg"), [-12.09, 4.81, -0.79, 7.07, 0.98], 0.005)
    for item in time:
        rows = [r for r in frames if r["event"] == item["event"]]
        near(array(rows, "ms"), np.arange(31) * 20)
        for axis, prefix in product(
            NAMES, ("real_", "sim_", "actual_mit_", "sim_mit_")
        ):
            array(rows, prefix + axis)
        near(
            array(rows, "sim_deg") - array(rows, "actual_deg"), array(rows, "error_deg")
        )
        near(float(rows[-1]["error_deg"]), float(item["err_600_deg"]))
    contact = read("contact/制动回放.csv", 135)
    axes = read("contact/制动逐轴.csv", 2160)
    need(
        len({r["id"] for r in contact}) == 135
        and len({(r["id"], r["axis"]) for r in axes}) == 2160,
        "trial identities",
    )
    wheels = read("contact/轮地分解.csv", 2025)
    checks = archive("contact/integrity.json")
    need(
        checks["step_matches"] == 2486
        and checks["substeps"] == 162000
        and checks["intervals"] == 405,
        "coverage",
    )
    change = []
    rate = []
    for event, x in zip(LABELS, time, strict=True):

        def trial(k):
            return one(contact, id=f"{event}_same_{k}_0_7_100")

        ref = float(trial("base")["error_deg"])
        near(ref, float(x["err_600_deg"]))
        change.append(float(trial("kd")["error_deg"]) - ref)
        a = [
            z for z in wheels if z["id"] == trial("base")["id"] and z["wheel"] == "all"
        ]
        need(len(a) == 3, "wheel summary")
        rate.append(float(array(a, "edge_load").sum() / array(a, "jz").sum()))
    near(rate, [0.242, 0.125, 0.058, 0.217, 0.108], 0.0005)
    near([change[1], change[3]], [-0.264, -0.203], 0.0005)
    legs = read("pd/腿位增益.csv", 35)
    need(sum(int(r["clips"]) for r in legs if r["key"] == "q") == 7146, "q mismatch")
    danger = one(read("floor/持续转向.csv", 14), id="D07_0.9_keep_full")
    need(
        danger["outcome"] == "attitude_reject"
        and int(danger["ticks"]) == 271
        and int(danger["clips"]) == 2133
        and int(danger["raw_off_ms"]) > 20 * int(danger["ticks"]),
        "D07",
    )
    need(
        one(read("pd/全程闭环.csv", 20), event="D07", mu=0.9, ratio=100)["err_600_deg"]
        == "",
        "incomplete window scored",
    )
    high = read("floor/独立合成持续转向.csv", 36)
    need(sum(int(r["clips"]) > 0 for r in high) == 7, "high friction counterexamples")
    return dict(
        tags=LABELS,
        angle_error_deg=array(time, "err_600_deg").tolist(),
        kd_effect_deg=change,
        near_limit_share=rate,
        d07_reject_s=0.02 * int(danger["ticks"]),
    )


def restart():
    d = read("重启差分.csv", 92)
    a, b, c = (
        array(d, "observed_" + k + "_deg") for k in ("at_release", "tail", "final")
    )
    near(a + b, c)
    need(sum(abs(b) > abs(a)) == 87, "phase timing")
    peak = int(np.argmax(abs(c)))
    near([a[peak], b[peak], c[peak]], [-0.36867, 7.12339, 6.75472], 0.00001)
    need(max(abs(array(d, "wait_if_clear_final_deg"))) < 0.136, "wait")
    near(array(d, "mit_first_change_ms_74"), 480.0)
    r = archive("restart.json")
    need(
        r["matches"] == 368 and r["direct"]["n"] == 460 and r["shaped"]["n"] == 96,
        "replay size",
    )
    z = read("整形重启差分.csv", 72)
    near(max(abs(array(z, "final_deg"))), 6.197, 0.0005)
    y = read("重启角度分解差值.csv", 92)
    need(
        sum(array(y, "rolling_deg") * array(y, "side_deg") < 0) == 83, "opposed moment"
    )
    need(archive("angle.json")["error"]["balance_deg"] <= 0.0311, "yaw balance")
    cross = archive("cross/cross.json")
    need(
        (cross["matched"], cross["clipped"], cross["clips"]) == (184, 58, 273),
        "crossover exceptions",
    )
    full = read("cross/交叉结果.csv", 736)
    need(
        sum(int(r["clips"]) > 0 for r in full if int(r["matched"])) == 0,
        "replayed source",
    )
    combos = read("cross/交叉差分.csv", 92)
    near(
        sum(array(combos, k + "_order_mean") for k in ("initial", "legs", "wheels")),
        array(combos, "total_tail_deg"),
    )
    clean = [k for k in combos if not int(k["bad_cells"])]
    need(len(clean) == 63, "complete cases")
    values = [
        float(np.mean(abs(array(clean, j + "_order_mean"))))
        for j in ("initial", "legs", "wheels")
    ]
    near(values, [1.94, 4.14, 0.23], 0.005)
    return dict(
        pairs=len(d),
        worst_delta_deg=c[peak],
        post_deg=b[peak],
        valid_crossover_groups=len(clean),
        mean_absolute_contributions_deg=values,
    )


def probes():
    xy = read("中速逐轴.csv", 9600)
    groups = read("摩擦与方向.csv", 3200)
    f = array(groups, "reversed") > 0
    both = array(groups, "both_sides") > 0
    need(
        (f.sum(), both.sum(), (f & both).sum()) == (1565, 1021, 299), "direction counts"
    )
    small = array(groups, "min_abs_deg")[f & both]
    bins = [int((small >= v).sum()) for v in (0.01, 0.02, 0.05)]
    need(bins == [88, 19, 0], "small reversals")
    nominal = [r for r in xy if r["mu"] == "0.7"]
    one_axis = (
        np.maximum(
            abs(array(nominal, "minus") - array(nominal, "reference")),
            abs(array(nominal, "plus") - array(nominal, "reference")),
        )
        .reshape(200, 16)
        .max(axis=1)
    )
    near(np.median(one_axis), 0.047, 0.0005)
    coupled = read("coupled/协同响应.csv", 9000)
    summary = read("coupled/协同分组.csv", 48)
    for k in ("clips", "limits", "failed"):
        near(array(summary, k), 0)
        for direction in ("plus", "minus"):
            near(array(coupled, direction + "_" + k), 0)
    out = []
    for mu, num in ((0.5, 23), (0.7, 5), (0.9, 5)):
        block = [r for r in coupled if float(r["mu"]) == mu]
        need(
            len({(r["case"], r["mode"], r["window"]) for r in block}) == 3000,
            "coupled grid",
        )
        change = (
            np.maximum(
                abs(array(block, "minus_shift")), abs(array(block, "plus_shift"))
            )
            .reshape(200, 15)
            .max(axis=1)
        )
        errors = abs(array(block, "reference") - array(block, "goal")).reshape(200, 15)
        near(errors, np.repeat(errors[:, 0:1], 15, axis=1))
        if mu == 0.7:
            need(sum(one_axis < errors[:, 0]) == 198, "single authority")
        target = array(block, "goal")
        base = array(block, "reference")
        crossing = np.logical_or(
            *[
                (base - target) * (array(block, d + "_final") - target) <= 0
                for d in ("plus", "minus")
            ]
        )
        near(crossing.astype(float), array(block, "crossed"))
        count = int(crossing.reshape(200, 15).any(axis=1).sum())
        need(
            count == num == int(one(summary, mu=mu, mode="any")["cases_crossed"]),
            "crossing count",
        )
        out.append(
            dict(
                mu=mu,
                median_error=np.median(errors[:, 0]),
                median_max_change=np.median(change),
                p95_max_change=np.percentile(change, 95),
                crossings=count,
            )
        )
    return dict(flip_bins=bins, minimum_median_deg=np.median(small), coupled=out)


def candidate():
    prec = read("precision/制动阈值.csv", 3600)
    need(
        all(
            r["outcome"] == "complete" and int(r["same_float_commands"]) == 1
            for r in prec
        ),
        "mode coverage",
    )
    changes = {}
    for mode in ("nominal", "above", "below", "float32", "last_up", "last_down"):
        g = [r for r in prec if r["encoding"] == mode]
        need(len(g) == 600, "size " + mode)
        need(
            all(
                (float(z["anchor"]) > 0) == (mode in ("above", "float32", "last_up"))
                for z in g
            ),
            "anchor",
        )
        if mode in ("last_up", "last_down"):
            need(
                all(
                    int(z["common_first_observation"])
                    and int(z["common_last_observation"])
                    for z in g
                ),
                "observations",
            )
        dv = abs(array(g, "delta_deg"))
        changes[mode] = dict(
            max_deg=max(dv), mean_deg=dv.mean(), over_one=int((dv > 1).sum())
        )
    near(changes["last_up"]["max_deg"], 3.232, 0.0005)
    near(changes["float32"]["max_deg"], 3.252, 0.0005)
    need(
        changes["last_down"]["max_deg"] < 2e-12
        and changes["last_up"]["over_one"] == 200,
        "one ULP",
    )
    plans = read("plan/解析预检.csv", 600)
    profile = archive("plan/accounting.json")
    need(
        not (
            profile["trained"]
            or profile["robot_io"]
            or profile["policy_samples"]
            or profile["updates"]
        ),
        "analytic only",
    )
    need(
        profile["actual_total_ticks"] == sum(array(plans, "total_ticks")) == 355920,
        "physics budget",
    )
    verified = read("contract/零输出一致性.csv", 600)
    need(len({z["raw_sha"] for z in verified}) == 200, "command codes")
    results = archive("contract/contract.json")
    need(
        results["zero_matches"] == 600
        and not any(
            results[k] for k in ("trainable", "deployments", "updates", "ppo_samples")
        ),
        "zero only",
    )
    for k in ("error_deg", "area_deg", "final_deg"):
        near(array(verified, k), array(plans, k))
    for k, v in {
        "width": 271,
        "active": 18,
        "phase_start": 0,
        "phase_end": 17,
        "slow_ticks": 18,
        "zero_exact": 1,
        "stop_ok": 1,
        "limits": 0,
        "clips": 0,
    }.items():
        near(array(verified, k), v)
    near(
        array(verified, "total"),
        sum(
            array(verified, k) for k in ("g04_form", "reset", "trajectory", "terminal")
        ),
    )
    costs = read("contract/末拍计分.csv", 3)
    near(array(costs, "extra_fraction"), [0.06532, 0.02305, 0.16628], 0.00001)
    return changes


def verify():
    spec = json.loads((HERE / "design.json").read_text())
    total = sum(f.is_file() for f in RESULT.rglob("*"))
    return dict(
        decision="defer",
        hardware=False,
        ppo=0,
        updates=0,
        proposed_max=budget(spec),
        unused_unique_validation=partition(spec),
        artifacts=total,
        release=release(),
        phase=restart(),
        probes=probes(),
        encoding=candidate(),
    )


if __name__ == "__main__":
    txt = json.dumps(verify(), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if sys.argv[1:] == ["--check"]:
        need((HERE / "summary.json").read_text() == txt, "summary stale")
        print("G05 evidence checks OK, decision defer, zero training and no robot")
    elif not sys.argv[1:]:
        print(txt, end="")
    else:
        raise ValueError("unknown argument")
