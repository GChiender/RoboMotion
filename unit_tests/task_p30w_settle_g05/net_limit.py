"""Which measured hold intervals are inconsistent with existing drive limits?"""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np, sys
import heading_total as net
from heading_total import Settled, ROOT, BASE, tl
from core_v03.continuous import project_calf

CLASS = Settled
CASE = (-1, 0.9, 1.3, 150, 20, 50)


def scenario(name):
    if name == "pilot":
        return net.programs(name)
    if name == "adjacent":
        return [
            (-1, 0.9, 1.3, 150, g, m)
            for g, m in product((1, 12, 19, 20, 21, 28, 45), (48, 49, 50, 51, 52))
        ]
    if name == "one":
        return [CASE]
    raise KeyError(name)


def probe(job):
    kind, k = job
    report = []

    class Inspect(CLASS):
        def step(self, omega, gravity, q, dq, command, mode="walk"):
            u = super().step(omega, gravity, q, dq, command, mode)
            pitch = u[4:12]
            goal = project_calf(pitch, q[4:12], dq[4:12])
            mask = abs(goal - pitch[:, 0]) > 1.0e-10
            if mask.any() or (k == CASE and 368 <= len(report) - 65 <= 374):
                t, v, ff, kp, kd, cap = pitch.T
                i = 1
                a = ff + kp * (t - q[4:12]) + kd * v
                b = a - (kp * 0.022 + kd) * dq[4:12]
                info = dict(
                    tick=len(report) - 65,
                    active=int(mask.sum()),
                    peak=max(abs(goal - t)),
                    fr_t=t[i],
                    fr_q=q[5],
                    fr_dq=dq[5],
                    fr_goal=goal[i],
                    fr_static=a[i],
                    fr_hold=b[i],
                    fr_cap=cap[i],
                    braking=self.braking,
                    rate=self.velocity[2],
                    request=command[2],
                    blend=self.blend,
                    weight=self.weight,
                )
                report.append(info)
            else:
                report.append({})
            if kind == "all" or (kind == "brake" and self.braking):
                pitch[:, 0] = goal
            return u

    r = net.turn(k, controller=Inspect)
    filtered = [z for z in report if z]
    return dict(kind=kind, count=sum(z["active"] for z in filtered), **r), [
        dict(kind=kind, **z) for z in filtered
    ] if k == CASE else []


if __name__ == "__main__":
    dest = ROOT / sys.argv[1]
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        a = list(p.map(probe, product(sys.argv[4:], scenario(sys.argv[3]))))
    tl.table(dest / "results.csv", sorted([x for x, y in a], key=lambda r: -len(r)))
    tl.table(dest / "times.csv", [r for x, y in a for r in y])
    for name in sys.argv[4:]:
        v = [x for x, y in a if x["kind"] == name]
        print(
            name,
            len(v),
            [r["status"] for r in v if r["failed"]][:3],
            sum(r["count"] for r in v),
        )
