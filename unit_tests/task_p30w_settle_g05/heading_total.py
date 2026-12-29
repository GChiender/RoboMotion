"""Bounded, unwrapped, two-part simulation turns. Uses only delayed IMU and a control-tick index."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
import sys
import numpy as np
from core_v03.controller import DT, YAW_CAP
from settled_spin import Settled
from core_v03.continuous import project_calf
from angle_control import Approach
from reverse import DELAY, yaw_rate
from independent import setup
from measure import ROOT, tl, sim
from review import BASE, rows, check
from waypoint_grid import keys


def residual(first, second, at_restart):
    if not np.isfinite((first, second, at_restart)).all() or not first or not second:
        raise ValueError("invalid turn")
    pending = first + second - at_restart
    if pending * second <= 0 or abs(pending) <= Approach.residual:
        raise ValueError("no remaining same-sign motion")
    return pending


class Braked(Settled):
    """Retain the original floor, gains, drive limits and joint feedback age."""

    def reset(self):
        super().reset()
        self.pitch_projections = 0
        self.max_pitch_adjustment = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.braking:
            target = project_calf(u[4:12], q[4:12], dq[4:12])
            diff = abs(target - u[4:12, 0])
            self.pitch_projections += int(np.sum(diff > 1.0e-10))
            self.max_pitch_adjustment = max(
                self.max_pitch_adjustment, float(diff.max())
            )
            u[4:12, 0] = target
        return u


class Route:
    """Explicit signed angles from command area. A zero gap is not a new yaw origin."""

    def __init__(self, r, n, g, m, s, controller):
        if (
            not np.isfinite(r)
            or not 0 < abs(r) <= YAW_CAP
            or s not in (-1, 1)
            or not all(type(z) is int and z > 0 for z in (n, g, m))
        ):
            raise ValueError("invalid arc or duration")
        self.r = r
        self.n = n
        self.g = g
        self.first = r * DT * n
        self.second = s * r * DT * m
        self.controller = controller
        self.status = "running"
        self.count = 0
        self.cumulative = 0.0
        self.integrated = 0.0
        self.waypoint = self.start = self.off = None
        self.plan = None
        self.nominal = 0.0
        self.sensed = 0.0

    def _stop(self, status):
        self.status = status
        self.off = self.count - 1
        return 0.0

    def next(self, tick, omega, down, cancel=False):
        if self.status != "running":
            return 0.0
        if cancel:
            return self._stop("cancelled")
        if type(tick) is not int or tick != self.count:
            return self._stop("missing")
        self.count += 1
        if (
            np.shape(omega) != (3,)
            or np.shape(down) != (3,)
            or not np.isfinite([omega, down]).all()
            or down[2] > -0.65
            or abs(np.linalg.norm(down) - 1.0) > 0.001
        ):
            return self._stop("invalid")
        rate = yaw_rate(omega, down)
        if tick == 0:
            self.initial = rate
        self.integrated = DT * (
            self.cumulative - 0.5 * self.initial + 0.5 * rate
        ) + DELAY * (rate - self.initial)
        self.cumulative += rate
        if self.waypoint is None:
            if tick >= 4 * self.n:
                return self._stop("timeout")
            if tick < self.n or np.sign(self.r) * self.integrated < abs(self.first):
                return self.r
            self.waypoint = tick
            self.start = tick + self.g
        if tick < self.start:
            return 0.0
        if self.plan is None:
            self.sensed = self.integrated
            try:
                self.nominal = residual(self.first, self.second, self.sensed)
            except ValueError:
                return self._stop("unreachable")
            self.plan = Approach(self.nominal, self.controller)
        z = self.plan.next(omega, down)
        if not z:
            return self._stop(self.plan.status)
        if z * self.second <= 0 or abs(z) > Approach.ceiling:
            return self._stop("invalid")
        return z


def programs(label):
    if label == "same":
        return [
            (1, *k[1:]) for name in ("phases", "distinct", "unused") for k in keys(name)
        ]
    if label == "reverse":
        folder = ROOT / "balanced"
        sources = [
            folder / (x + ".csv")
            for x in [
                "sweep",
                "add",
                "extra",
                "phase",
                "joints",
                "check",
                "waypoints",
                "short",
                "independent",
            ]
        ] + [BASE / "blind/new.csv"]
        return sorted(
            {
                (-1, float(r["mu"]), float(r["r"]), int(r["n"]), 1, int(r["m"]))
                for f in sources
                for r in rows(f)
                if r["mode"] == "both"
            }
        )
    if label == "pilot":
        return list(
            product(
                [-1, 1], [0.5, 0.7, 0.9], [-1.3, 1.3], [150], [1, 20, 45], [50, 150]
            )
        )
    if label == "new":
        return list(
            product(
                [-1, 1],
                [0.54, 0.66, 0.79, 0.87],
                [-1.3, 1.3],
                [152, 182],
                [1, 4, 12, 28, 42],
                [23, 50, 106, 180],
            )
        )
    raise KeyError(label)


def score(d, plan):
    a, j, k = plan.waypoint, plan.start, plan.off
    z = d["request"]
    check(a is not None and k > j and k + 200 == len(z), "turn length")
    check(
        np.all(z[:a] == plan.r)
        and not z[a:j].any()
        and np.all(z[j:k] * plan.second > 0)
        and not z[k:].any(),
        "unexpected commands",
    )
    ref = d["reference"]
    accept = d["accepted"]
    last_accepted = np.r_[0.0, accept[:-1]]
    check(all(np.isfinite(x).all() for x in d.values()), "non-finite motion")
    check(
        np.max(abs(ref)) <= Approach.ceiling and np.max(abs(z)) <= YAW_CAP,
        "request guard",
    )
    np.testing.assert_allclose(
        accept,
        last_accepted + np.clip(ref - last_accepted, -0.1, 0.1),
        rtol=0.0,
        atol=1.0e-12,
    )
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    first, last = np.degrees([plan.first, plan.second])
    target = first + last
    short, stop = [np.median(y[i - 25 : i]) for i in (k + 75, k + 200)]

    def quiet(endpoint):
        b = d["body"][40 * (endpoint - 25) : 40 * endpoint, :6]
        return int(
            np.linalg.norm(b[:, :3], axis=1).max() < 0.03
            and np.linalg.norm(b[:, 3:], axis=1).max() < 0.06
        )

    forces = d["normal"]
    contact = {}
    for f, label in zip(forces.T, ("fl", "fr", "rl", "rr"), strict=True):
        contact[label + "_peak_n"] = f.max()
        contact[label + "_mean20_n"] = np.convolve(
            f, np.ones(40) * 0.025, "valid"
        ).max()
    return dict(
        request_sha=sha256(z.tobytes()).hexdigest(),
        prior_sha=sha256(d["mit"][:j].tobytes()).hexdigest(),
        accepted_peak=max(abs(accept)),
        first_s=a * DT,
        active_s=(k - j) * DT,
        first_goal=first,
        last_goal=last,
        target_deg=target,
        first_error=y[a] - first,
        gap_turn=y[j] - y[a],
        restart_yaw=y[j],
        integrated_deg=np.degrees(plan.sensed),
        internal_goal=np.degrees(plan.nominal),
        final_deg=stop,
        short_error=short - target,
        error=stop - target,
        relative_error=stop - y[j] - last,
        release_deg=y[k],
        short_quiet=quiet(k + 75),
        quiet500=quiet(k + 200),
        pre=(abs(d["pre"]) >= 15).sum(),
        wheel=(abs(d["mit"][:, 12:, 1]) >= 15).sum(),
        pre_peak=abs(d["pre"]).max(),
        final_peak=abs(d["mit"][:, 12:, 1]).max(),
        max_xy=np.linalg.norm(d["pos"][j:, :2] - d["pos"][j, :2], axis=1).max(),
        clips=d["clips"].sum(),
        **{"cycle_" + k: v for k, v in sim.response(d, 0, len(z)).items()},
        **contact,
    )


def success(r):
    return bool(
        r["status"] == "released"
        and r["short_quiet"]
        and r["quiet500"]
        and r["zero_ticks"] == 200
        and not (r["pre"] or r["wheel"] or r["clips"])
        and max(abs(r["first_error"]), abs(r["short_error"]), abs(r["error"])) <= 2
        and max(r["cycle_wz"], r["cycle_psi_dot"]) <= 1.3
    )


def turn(key, path=None, controller=Braked):
    s, mu, r, n, g, m = key
    a = dict(zip("sign mu r n g m".split(), key, strict=True))
    info = {}
    try:
        with setup(info, None, 200):
            w = sim.warm(mu, [], controller)
            plan = Route(r, n, g, m, s, w.controller)
            rec = sim.Recorder(w, 4 * n + g + 5 * m + 600)
            while plan.status == "running":
                cmd = plan.next(len(rec.data), w.gyro, w.down)
                if plan.status == "running":
                    rec.tick(cmd)
            if plan.status != "released":
                return dict(**a, status=plan.status, failed=1)
            for _ in range(200):
                rec.tick(0.0, True)
            d = rec.finish()
            a.update(
                status=plan.status,
                **info,
                **score(d, plan),
                pitch_projections=getattr(w.controller, "pitch_projections", 0),
                max_pitch_adjustment=getattr(w.controller, "max_pitch_adjustment", 0.0),
            )
            if path is not None:
                dest = path / ("_".join(map(str, key)) + ".npz")
                with dest.open("xb") as f:
                    np.savez_compressed(
                        f, **d, start=plan.start, off=plan.off, waypoint=plan.waypoint
                    )
    except (KeyError, ValueError, AssertionError) as exc:
        return {**a, "status": repr(exc), "failed": 1}
    return dict(**a, failed=int(not success(a)))


def run(folder, workers, labels):
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for label in labels:
            ids = programs(label)
            for offset in range(0, len(ids), 360):
                block = list(pool.map(turn, ids[offset : offset + 360]))
                tl.table(
                    folder / f"{label}_{offset:04d}.csv",
                    sorted(block, key=lambda r: -len(r)),
                )
                done = [r for r in block if r["status"] == "released"]
                print(
                    label,
                    offset,
                    len(block),
                    sum(r["failed"] for r in block),
                    *[
                        round(max(abs(r[n]) for r in done), 5)
                        for n in (
                            "first_error",
                            "short_error",
                            "error",
                            "cycle_wz",
                            "max_xy",
                        )
                    ]
                    if done
                    else [],
                    flush=True,
                )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
