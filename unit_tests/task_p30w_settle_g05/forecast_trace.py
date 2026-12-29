"""Check a decaying hip preview in the fixed-history simulator."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np, sys
from guard_review import detail, ident
from heading_repeat import verify_row
from review import BASE, rows, check
from joint_guard import data
from release_bound import Reserved, setup, NAME, activate, suite
from measure import tl


class Capture(Reserved):
    at_stop = None

    def criterion(self, s, left, rate, h):
        self.at_stop = (s * left, s * rate, s * h, s * self.older)
        return super().criterion(s, left, rate, h)


def trace(job):
    k, ref = job
    state = []

    def create(*a):
        route = Capture(*a)
        state.append(route)
        return route

    with activate(), patch.object(suite, "setup", lambda n: (setup(n)[0], create)):
        d, r = suite.trial((NAME, *k))
    verify_row(ref, r)
    left, rate, h, previous = state[0].at_stop
    return dict(
        **{f: r[f] for f in "label sign mu r n g m".split()},
        left_deg=np.degrees(left),
        rate=rate,
        recent_deg=np.degrees(h),
        older_deg=np.degrees(previous),
        decline_deg=np.degrees(previous - h),
        mit=r["final_mit"],
    )


def group(stage):
    old = detail(data(BASE / ("sustained_" + stage)))
    current = detail(data(BASE / ("reserve_" + stage)))
    check(set(old) == set(current), "paired route count")
    jobs = []
    for k, r in current.items():
        diff = r["final_mit"] != old[k]["final_mit"]
        check(diff == bool(int(r["area_veto"])), "unrelated modification")
        if diff:
            jobs.append((k, r))
    return old, current, jobs


def compare(stage, a):
    old, current, jobs = group(stage)
    check({k for k, r in jobs} == set(detail(a)), "missing activation")
    for r in a:
        k = ident(r)
        check(r["mit"] == current[k]["final_mit"], "unverified release")
        for f in ("short_error", "error", "late_error", "max_xy", "cycle_rl_20n"):
            r["old_" + f] = float(old[k][f])
            r["new_" + f] = float(current[k][f])
    return a


if __name__ == "__main__":
    stage = sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        a = list(pool.map(trace, group(stage)[2]))
    tl.table(BASE / ("observed_" + stage + ".csv"), compare(stage, a))
    print(stage, len(a), flush=True)
