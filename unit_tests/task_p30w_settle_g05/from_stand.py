"""Exact unwrapped yaw from rest. Only the local MuJoCo simulator, no policy or device."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import product
from hashlib import sha256
from unittest.mock import patch
import sys
import numpy as np
import independent
from angle_control import Approach, DT
from heading_total import Braked
from delay_check import CONDITIONS, delayed
from measure import sim, tl
from review import ROOT, BASE, check, close, rows

ANGLES = (10, 15, 30, 60, 90, 180, 360, 1080)


def sweep():
    return [
        (mu, deg * sign) for mu, sign, deg in product([0.5, 0.7, 0.9], [-1, 1], ANGLES)
    ]


class Stand(Approach):
    """Same release test as the final part of StopRoute, with no previous movement."""

    def __init__(self, deg, controller):
        if (
            not isinstance(deg, (int, float))
            or isinstance(deg, bool)
            or not np.isfinite(deg)
            or not 0.0 < abs(deg) <= 1080.0
        ):
            raise ValueError("finite nonzero goal up to three turns required")
        super().__init__(float(np.radians(deg)), controller)

    def next(self, tick, omega, down, cancel=False):
        if self.status != "running":
            return 0.0
        if type(tick) is not int or tick != self.ticks:
            self.status = "missing"
            return 0.0
        z = super().next(omega, down, cancel=cancel)
        if (
            z
            and self.sign * self.last >= self.terminal
            and self.sign * (self.target - self.angle)
            <= 1.5 * DT * self.sign * self.last
        ):
            self.ticks -= 1
            self.status = "released"
            return 0.0
        return z


def classify(r):
    if r["status"] != "released":
        return r["status"]
    failures = []
    if not all(abs(float(r[k])) <= 2.0 for k in ["short_deg", "error_deg"]):
        failures.append("angle")
    if not all(0 <= float(r[k]) <= 1.3 for k in ["peak_wz", "peak_heading"]):
        failures.append("rate")
    if any(int(r[k]) for k in ["clips", "wheel", "pre"]):
        failures.append("drive")
    if not all(int(r[k]) == 1 for k in ["quiet1500", "quiet4000"]):
        failures.append("motion")
    return "+".join(failures) or "ok"


def quiet(d, step):
    v = d["body"][(step - 25) * 40 : step * 40, :6]
    check(v.shape == (1000, 6), "tail coverage")
    return int(
        max(np.linalg.norm(v[:, :3], axis=1)) < 0.03
        and max(np.linalg.norm(v[:, 3:6], axis=1)) < 0.06
    )


def score(d, target, active, tail):
    check(
        active > 0
        and tail in (200, 500)
        and len(d["yaw"]) == active + tail
        and len(d["body"]) == 40 * (active + tail),
        "duration",
    )
    check(all(np.isfinite(q).all() for q in d.values()), "finite data")
    check(
        min(d["request"][:active] * target) > 0
        and not any(d["request"][active:])
        and not d["reference"][active:].any(),
        "release",
    )
    close(d["reference"], d["request"], "different reference")
    prev = np.r_[0.0, d["accepted"][:-1]]
    close(d["accepted"], prev + np.clip(d["request"] - prev, -0.10, 0.10), "speed slew")
    check(max(abs(d["accepted"])) <= Approach.ceiling + 1e-12, "speed ceiling")
    a = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    short, stop = [float(np.median(a[active + k - 25 : active + k])) for k in (75, 200)]
    b = sim.response(d, 0, active + 200)
    data = dict(
        active_s=active * DT,
        at_zero=a[active],
        short_deg=short - target,
        error_deg=stop - target,
        final_deg=stop,
        quiet1500=quiet(d, active + 75),
        quiet4000=quiet(d, active + 200),
        late_deg="",
        quiet10000="",
        slow_shift="",
        pre=(abs(d["pre"]) >= 15).sum(),
        wheel=(abs(d["mit"][:, 12:, 1]) >= 15).sum(),
        clips=d["clips"].sum(),
        peak_wz=b["wz"],
        peak_heading=b["psi_dot"],
        peak_wheel=abs(d["mit"][:, 12:, 1]).max(),
        peak_ref=max(abs(d["reference"])),
        max_xy=np.linalg.norm(
            d["pos"][: active + 200, :2] - d["pos"][0, :2], axis=1
        ).max(),
        rl_n=b["rl_n"],
        rl_20n=b["rl_20n"],
        all_n=b["all_n"],
        peak_norm=np.linalg.norm(d["body"][:, :3], axis=1).max(),
        sha=sha256(d["mit"][: active + 200].tobytes()).hexdigest(),
        origin=d["yaw"][0],
    )
    if tail == 500:
        t = np.median(a[-25:])
        data.update(
            late_deg=t - target, quiet10000=quiet(d, active + 500), slow_shift=t - stop
        )
        k = sim.response(d, 0, active + tail)
        check(
            max(k["wz"], k["psi_dot"]) <= max(b["wz"], b["psi_dot"]),
            "late velocity excursion",
        )
    for limb, v in zip(
        ("FL", "FR", "RL", "RR"), d["normal"][: (active + 200) * 40].T, strict=True
    ):
        data[limb + "_n"] = v.max()
        data[limb + "_20n"] = np.convolve(v, np.full(40, 0.025), "valid").max()
    return data


def movement(w, target, tail):
    plan = Stand(target, w.controller)
    rec = sim.Recorder(w, plan.timeout + tail)
    while plan.status == "running":
        z = plan.next(len(rec.data), w.gyro, w.down)
        if z:
            rec.tick(z)
    check(plan.status == "released" and plan.ticks == len(rec.data), plan.status)
    for _ in range(tail):
        rec.tick(0.0, True)
    d = rec.finish()
    r = score(d, target, plan.ticks, tail)
    r.update(
        status=plan.status,
        imu_deg=np.degrees(plan.angle),
        estimate_bias=np.degrees(plan.angle) - r["at_zero"],
    )
    return r, d


def one(job):
    dest, label, mu, target, paired = job
    key = dict(label=label, mu=mu, target=target, part=1, pair=int(paired))
    cls = delayed(independent.World, label)
    data = []
    tail = 200 if paired else 500
    with patch.object(independent, "World", cls), independent.setup({}, None, tail):
        try:
            w = sim.warm(mu, [], Braked)
            first_tick = w.tick
            origin = w.data.qpos[:2].copy()
            first_angle = 0.0
            for n, r in enumerate([target, -target] if paired else [target]):
                key.update(part=n + 1, target=r)
                result, d = movement(w, r, tail)
                out = dict(**key, **result, result=classify(result))
                y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
                if not n:
                    previous = d["yaw"].copy()
                    first_angle = 0.0
                else:
                    joined = np.unwrap(np.r_[previous, d["yaw"]] - previous[0])
                    first_angle = np.degrees(joined[len(previous)])
                    close(
                        np.degrees(joined[len(previous) :]),
                        first_angle + y,
                        "turn count",
                    )
                out.update(
                    net_deg=first_angle + out["final_deg"],
                    xy_stop=np.linalg.norm(d["pos"][len(y) - tail + 199, :2] - origin),
                    finish_tick=w.tick - first_tick,
                )
                data.append(out)
                if dest and label == "nominal":
                    name = (
                        "pair" if paired else "single"
                    ) + f"_{mu}_{target}_{n + 1}.npz"
                    with (dest / name).open("xb") as f:
                        np.savez_compressed(f, **d)
        except (AssertionError, KeyError, ValueError) as e:
            data.append(dict(**key, status=repr(e), result="abort"))
    return data


def run(folder, n, labels):
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(n) as pool:
        for label in labels:
            jobs = [(folder, label, mu, target, False) for mu, target in sweep()]
            if label == "nominal":
                jobs.extend(
                    (folder, label, mu, target, True)
                    for mu, target in sweep()
                    if abs(target) == 1080
                )
            data = [r for group in pool.map(one, jobs) for r in group]
            tl.table(folder / (label + ".csv"), sorted(data, key=lambda r: -len(r)))
            print(label, len(data), Counter(r["result"] for r in data), flush=True)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:] or CONDITIONS)
