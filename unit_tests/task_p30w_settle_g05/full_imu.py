"""Full-turn integration of already arrived inertial samples for offline simulation only."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import sys
import numpy as np

from heading_total import Braked, DT, score, success, sim, setup, tl
from imu_quadrature import Increment, paired
from net_candidate import develop
from net_stop import StopRoute
from review import ROOT, BASE, check, close
from route_probe import CASES, prefix

LONG = (1, 0.9, -1.3, 201, 1, 150)
CHECKS = [*CASES, LONG]


class FineRoute(StopRoute):
    """The first-leg integral includes the zero gap. The second starts at the last delayed sample."""

    def sample(self, t, omega, gravity):
        if self.status == "running":
            try:
                self.increment.add(t, omega, gravity)
            except (AttributeError, ValueError, TypeError):
                self._stop("invalid")

    def next(self, tick, omega, down, cancel=False):
        if (
            self.status != "running"
            or cancel
            or type(tick) is not int
            or tick != self.count
        ):
            return super().next(tick, omega, down, cancel)
        try:
            if not tick:
                self.increment = Increment(omega, down)
            else:
                # Both base integrators implement a 20 ms trapezoid and the
                # same 5 ms end correction. Only replace the trapezoid.
                correction = self.increment.read(tick, omega, down)
                self.cumulative += correction / DT
                if self.plan is not None:
                    self.plan.angle += correction
        except (ValueError, TypeError):
            return self._stop("invalid")
        return super().next(tick, omega, down, cancel)


def motion(k, tail=200, site=None, route=FineRoute):
    s, mu, r, n, g, m = k
    info = {}
    with setup(info, site, tail):
        w = sim.warm(mu, [], Braked)
        p = route(r, n, g, m, s, w.controller)
        history = []

        class Capture(sim.Recorder):
            def record(self):
                # Same simulated gyro and gravity sensor as the normal
                # decision path. Samples are timestamped, then delayed.
                t = self.w.tick - self.origin
                gy = self.w.data.qvel[3:6].copy()
                down = self.w.gravity()
                p.sample(t, gy, down)
                history.append(np.concatenate((gy, down)))

            def sample(self, model, data):
                super().sample(model, data)
                if p.status == "running" and self.count % 40 in (10, 20, 30):
                    self.record()

        rec = Capture(w, 4 * n + g + 5 * m + 400 + tail)
        while p.status == "running":
            z = p.next(len(rec.data), w.gyro, w.down)
            if p.status == "running":
                rec.record()
                if p.status == "running":
                    rec.tick(z)
        check(
            p.status == "released" and p.off == len(rec.data),
            ("route status", p.status),
        )
        for _ in range(tail):
            rec.tick(0.0, True)
        d = rec.finish()
    check(
        len(history) == p.off * 4 and p.start - p.waypoint == g,
        "lost inertial samples or changed zero gap",
    )
    d.update(
        packet=np.array(history),
        boundary=history[0],
        start=np.asarray(p.start),
        off=np.asarray(p.off),
        waypoint=np.asarray(p.waypoint),
    )
    return d, p, info


def inertial(d, p):
    full = d["packet"]
    a = p.start
    totals = paired(d, p.off)
    head = paired({**d, "packet": full[: 4 * a]}, a)
    close(
        [totals[1], head[1]],
        np.degrees([p.integrated, p.sensed]),
        "independent preintegration",
    )
    close(p.integrated, p.sensed + p.plan.angle, "discontinuity at restart")
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    return dict(
        frames=len(full),
        packet_hash=sha256(full.tobytes()).hexdigest(),
        sparse_onset=head[0] - y[a],
        fine_onset=head[1] - y[a],
        sparse_release=totals[0] - y[p.off],
        fine_release=totals[1] - y[p.off],
        imu_release=totals[1],
    )


def evaluate(k, d, p, info):
    short = prefix(d, p.off + 200)
    row = score(short, p)
    a = dict(zip("sign mu r n g m".split(), k, strict=True))
    a.update(
        status=p.status,
        **info,
        **row,
        **inertial(d, p),
        pitch_projections=p.controller.pitch_projections,
        max_pitch_adjustment=p.controller.max_pitch_adjustment,
    )
    if info["zero_ticks"] != 200:
        a.update(
            zero_ticks=200,
            mit_hash=sha256(short["mit"].tobytes()).hexdigest(),
            drift_after_1500_deg=row["error"] - row["short_error"],
            range_last500_deg=np.ptp(np.degrees(np.unwrap(short["yaw"]))[-25:]),
        )
    a["failed"] = int(not success(a))
    return a


def simulate(k):
    try:
        return evaluate(k, *motion(k))
    except (ValueError, KeyError, AssertionError) as exc:
        return dict(
            zip("sign mu r n g m".split(), k, strict=True), status=repr(exc), failed=1
        )


def grids(label):
    if label == "focus":
        return CHECKS
    if label == "around":
        return list(
            product(
                (1,),
                (0.88, 0.9),
                (-1.3, 1.3),
                range(199, 204),
                (1, 2, 3),
                (149, 150, 151),
            )
        )
    if label == "supplement":
        from bounded_pairs import plan

        return plan()[1]
    return develop(label)


def run(folder, workers, labels):
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for label in labels:
            ids = grids(label)
            for start in range(0, len(ids), 240):
                data = list(pool.map(simulate, ids[start : start + 240]))
                tl.table(
                    folder / f"{label}_{start:04d}.csv",
                    sorted(data, key=lambda r: -len(r)),
                )
                complete = [x for x in data if x["status"] == "released"]
                print(
                    label,
                    start,
                    len(data),
                    sum(x["failed"] for x in data),
                    *[
                        round(
                            max((abs(float(q[name])) for q in complete), default=-1), 6
                        )
                        for name in "first_error short_error error cycle_wz cycle_psi_dot max_xy fine_release".split()
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
