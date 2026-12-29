"""Remeasure the short real record and the pulse grid, in simulation only."""

import sys
from pathlib import Path
from types import FunctionType
import numpy as np

from core_v01 import real
from core_v01.__main__ import simulate
from core_v03 import transient
from signals import NAMES, check
from native import rms
from validation import HERE, read, save, write, table, need, digest, utc
import assess
import clock_audit as ca
import pulse
import transient_check as tc
import settle_check as sc

OUT = HERE / "short"
MODELS = dict(v02=ca.Old, v031=ca.Clock, v035=ca.Controller, v036=transient.Controller)


def acceptable(target, base, new, overall):
    a, b = overall["v035"], overall["v036"]
    return bool(
        abs(new["last_deg"] - target) < abs(base["last_deg"] - target)
        and new["yaw_rmse"] < base["yaw_rmse"]
        and not overall["new_failure"]
        and b["mae"] <= a["mae"]
        and b["max_abs"] <= a["max_abs"]
        and not b["stop_issues"]
        and not b["clip_cases"]
    )


def remeasure():
    a = ca.raw()
    lo, hi = read(ca.METADATA)[1]["command_intervals"][0]["board_ns"]
    t = np.arange(lo - 200_000_000, hi + 1_500_000_000, ca.STRIDE, dtype=np.int64)
    d = ca.measured(a, t)
    u = ca.drive(a, t, 0)
    timestamps = {
        k + "_ns": a[k + "_board_ns"][real.prior(a[k + "_board_ns"], t)]
        for k in ("imu", "state", "target", "cmd")
    }
    check(dict(axis_names=NAMES, board_ns=t, u=u, **d, **timestamps))
    y = real.yaw(d["imu"][:, 6:10])
    yaw = np.degrees(y - y[0])
    gyro = d["imu"][:, 3:6]
    measured = np.c_[d["state"][:, :12, 0], d["state"][:, 12:, 1]]
    traces = dict(
        board_ns=t,
        t=(t - lo) * 1e-9,
        axes=np.asarray(NAMES),
        **timestamps,
        cmd_raw=a["cmd"][real.prior(a["cmd_board_ns"], t)],
        cmd=u,
        mit_raw=d["target"],
        imu_raw=d["imu"],
        state_raw=d["state"],
        measured=measured,
        measured_deg=yaw,
    )
    frozen = read(ca.FOLDER / "D02.json")
    need(float(np.median(yaw[-25:])) == frozen["real_final_deg"], "real angle")
    info = dict(
        label=frozen["label"],
        real_final_deg=frozen["real_final_deg"],
        request_s=frozen["request_s"],
        real_peak_rate=frozen["real_peak_rate"],
        frames=len(t),
        models=[],
    )
    axes = []
    for key, cls in MODELS.items():
        ctl = cls()
        v = simulate(
            [("D02", "walk", cmd) for cmd in u],
            real.observed_initial(d),
            controller=ctl,
        )
        sim = np.degrees(v["yaw"] - v["yaw"][0])
        fb = np.c_[v["q"][:, :12], v["dq"][:, 12:]]
        error = fb - measured
        ctrl_mixed = np.c_[v["mit"][:, :12, 0], v["mit"][:, 12:, 1]]
        for i, name in enumerate(NAMES):
            z = error[:, i]
            row = dict(
                version=key,
                axis=name,
                unit="rad" if i < 12 else "rad/s",
                rmse=rms(z),
                bias=float(z.mean()),
                peak_abs=float(abs(z).max()),
                time_of_peak_s=float(traces["t"][abs(z).argmax()]),
                measured_mean=float(measured[:, i].mean()),
                simulated_mean=float(fb[:, i].mean()),
                wheel_target_bias=None
                if i < 12
                else float((ctrl_mixed[:, i] - d["target"][:, i, 1]).mean()),
            )
            axes.append(row)
        speed, rate = [
            float(np.linalg.norm(z)) for z in np.split(v["post_final_qvel"][:6], 2)
        ]
        stats = dict(
            version=key,
            clips=int(v["saturation"][-1].sum()),
            yaw_rmse=rms(sim - yaw),
            last_deg=float(np.median(sim[-25:])),
            final_error_deg=float(np.median(sim[-25:] - yaw[-25:])),
            peak_rate=float(v["velocity"][:, 5].max()),
            leg=rms(error[:, :12]),
            wheel=rms(error[:, 12:]),
            gyro=rms(v["velocity"][:, 5] - gyro[:, 2]),
            speed=speed,
            rate=rate,
        )
        if key != "v036":
            ref = next(r for r in frozen["models"] if r["version"] == key)
            need(
                all(ref[k] == val for k, val in stats.items()), "D02 reference changed"
            )
        np.testing.assert_array_equal(
            v["accepted"], traces.get("v02_accepted", v["accepted"])
        )
        stats.update(
            gyro_xyz=[rms(z) for z in (v["velocity"][:, 3:6] - gyro).T],
            wheel_limits=int((abs(ctrl_mixed[:, 12:]) >= 15.0).sum()),
            triggers=int(getattr(ctl, "short_hits", 0)),
            worst_leg=max(axes[-16:-4], key=lambda r: r["rmse"])["axis"],
            worst_wheel=max(axes[-4:], key=lambda r: r["rmse"])["axis"],
            max_xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        )
        info["models"].append(stats)
        traces.update(
            {
                key + "_" + k: z
                for k, z in dict(
                    accepted=v["accepted"],
                    mit=v["mit"],
                    gyro=v["velocity"][:, 3:6],
                    base=v["base"],
                    feedback=fb,
                    deg=sim,
                ).items()
            }
        )
    info["same_v031"] = all(
        np.array_equal(traces["v031_" + k], traces["v036_" + k])
        for k in ("mit", "feedback", "gyro", "base", "accepted", "deg")
    )
    return info, axes, traces


def compare_prior():
    tc.config().high().check(tc.ROOT)
    tests = assess.suite(tc.ROOT)
    files = [
        "pairs/pairs.json",
        "pairs/rows.json",
        "pairs/candidate_first.npz",
        "pairs/candidate_second.npz",
        "changes/rows.json",
        "speeds/rows.json",
        "pauses/rows.json",
        "spins/rows.json",
        "compatibility/flat.csv",
        "rooms/rooms.csv",
    ]
    for f in files:
        need(digest(sc.ROOT / f) == digest(tc.ROOT / f), "prior suite changed " + f)
    assess.evidence(tc.LOW, read(tc.LOW / "index.json")["files"])
    need(
        tc.config().low().identity() == read(tc.LOW / "run.json")["source"],
        "low inputs",
    )
    need(digest(tc.LOW / "grid.json") == digest(sc.LOW / "grid.json"), "low changed")
    tests.update(
        low=sum(r["model"] == "new" for r in read(tc.LOW / "grid.json")), exact=files
    )
    from g04 import experiment as g

    direct = FunctionType(
        g.direct.__code__, {**vars(g), "Controller": transient.Controller}
    )
    assess.evidence(g.PREFLIGHT, read(g.PREFLIGHT / "receipt.json")["hashes"])
    for key, cmd in [("six", g.g2.p.COMMANDS), ("eight", g.g2.RESERVED)]:
        frozen = g.read(g.PREFLIGHT / (key + ".pt"))
        direct(frozen["data"], frozen["end_pose"], cmd)
        tests[key] = len(cmd)
    return tests


def cases():
    rows = read(pulse.FOLDER / "rows.json")
    out = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        diff = abs(b["error_deg"]) - abs(a["error_deg"])
        if b["wheel_limits"] or b["opposite"] or diff > 0:
            out.append(
                dict(
                    shape=b["shape"],
                    w=b["w"],
                    ticks=b["ticks"],
                    target_deg=b["target_deg"],
                    v035_error=a["error_deg"],
                    v036_error=b["error_deg"],
                    abs_increase=diff,
                    limits=b["wheel_limits"],
                    opposite=b["opposite"],
                )
            )
    return sorted(out, key=lambda r: -r["abs_increase"])


def results():
    study = pulse.verify()
    info, axes, traces = remeasure()
    old, new = info["models"][-2:]
    matrix = study["all"]
    checks = compare_prior()
    tradeoffs = dict(
        wheel_feedback=new["wheel"] > old["wheel"],
        gyro=new["gyro"] > old["gyro"],
        new_wheel_limits=matrix["v036"]["wheel_limits"]
        > matrix["v035"]["wheel_limits"],
        worst_tilt=matrix["v036"]["max_tilt"] > matrix["v035"]["max_tilt"],
    )
    ok = acceptable(info["real_final_deg"], old, new, matrix)
    report = dict(
        training_samples=0,
        checks=checks,
        short=info,
        grid=study,
        angle_and_stop=ok,
        tradeoffs=tradeoffs,
        retain_previous=not ok or any(tradeoffs.values()),
    )
    return report, axes, traces, cases()


def manifest():
    paths = [
        Path(__file__).resolve(),
        HERE / "test_pulse_review.py",
        tc.LOW / "index.json",
        tc.ROOT / "run.json",
        ca.FOLDER / "index.json",
        pulse.FOLDER / "index.json",
        HERE / "release/index.json",
    ]
    return {str(f.relative_to(HERE)): digest(f) for f in paths}


def audit(store=False):
    inputs = manifest()
    report, axes, traces, issues = results()
    if store:
        OUT.mkdir(exist_ok=False)
        write(OUT / "results.json", report)
        write(OUT / "axes.json", axes)
        write(OUT / "tradeoffs.json", issues)
        table(OUT / "D02逐轴.csv", axes)
        table(OUT / "短转退化与反号.csv", issues)
        save(OUT / "D02.npz", traces)
        write(
            OUT / "index.json",
            dict(
                end=utc(),
                inputs=inputs,
                files={f.name: digest(f) for f in OUT.iterdir()},
            ),
        )
    index = read(OUT / "index.json")
    assess.evidence(OUT, index["files"])
    need(index["inputs"] == inputs == manifest(), "audit inputs")
    need(
        read(OUT / "results.json") == report
        and read(OUT / "axes.json") == axes
        and read(OUT / "tradeoffs.json") == issues,
        "report",
    )
    with np.load(OUT / "D02.npz", allow_pickle=False) as z:
        need(set(z.files) == set(traces), "keys")
        for k, x in traces.items():
            np.testing.assert_array_equal(x, z[k])
    return report


if __name__ == "__main__":
    z = audit(sys.argv[1:] == ["--save"])
    print(
        "D02 and 1200 pulse pairs checked",
        z["angle_and_stop"],
        z["tradeoffs"],
        "retain V035",
        z["retain_previous"],
    )
