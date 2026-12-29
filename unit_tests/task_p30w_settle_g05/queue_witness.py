"""Reproduce delayed braking traces in full, and rescore raw gyro, MIT and solver steps."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
import sys
import numpy as np
from pair_transients import EXAMPLES
from rebound import SLOW
from route_probe import measure, NEIGHBOR
from audit_transients import score
from stand_guard import run as run_bound, inspect_tail, row, problems
from pair_rule import run as run_rule
from review import rows, load_trace, BASE, check, close
from delay_check import CONDITIONS
from guard_review import ident, detail
from heading_repeat import verify_row
from joint_guard import data
from measure import tl

CASES = {**EXAMPLES, "settle": SLOW, "neighbor": NEIGHBOR}


def sha(x):
    return sha256(x.tobytes()).hexdigest()


def checks(d, r):
    problems(r)
    k = ident(r)[1]
    t = int(d["off"])
    j = int(d["start"])
    z = score(d)
    metrics = measure(k, d)
    q = inspect_tail(d, float(r["target_deg"]))
    for key, v in q.items():
        check(str(v) == r[key], ("changed tail", key))
    for name, v in [
        ("prior_sha", d["mit"][:j]),
        ("mit_hash", d["mit"][: t + 200]),
        ("packet_hash", d["packet"]),
        ("request_sha", d["request"][: t + 200]),
    ]:
        check(r[name] == sha(v), ("changed trace", name))
    check(len(d["packet"]) == 4 * t == int(r["frames"]), "gyro length")
    close(
        d["packet"][1:, 0:3],
        d["body"][9 : 40 * t - 1 : 10, 3:6],
        "full rate gyro stream",
    )
    close(
        [
            z["peak_heading"],
            z["peak_body"],
            z["final"],
            z["first_zero"],
            z["late_drift"],
        ],
        [
            float(r[key])
            for key in (
                "cycle_psi_dot",
                "cycle_wz",
                "final_deg",
                "release_deg",
                "drift_after_1500_deg",
            )
        ],
        "substep peaks or angles",
    )
    close(
        [
            metrics["error_75"],
            metrics["error_200"],
            metrics["error_500"],
            metrics["last_active_ms"],
        ],
        [
            float(r[key])
            for key in ("short_error", "error", "late_error", "late_last_ms")
        ],
        "angle and rest",
    )
    check(
        all(
            str(metrics["quiet_" + str(i)]) == r[name]
            for i, name in zip(
                (75, 200, 500), ("short_quiet", "quiet500", "late_still"), strict=True
            )
        ),
        "rest flags",
    )
    f = d["normal"][: (t + 200) * 40]
    close(
        [f.max(), max(f[:, 2]), np.convolve(f[:, 2], np.ones(40) / 40, "valid").max()],
        [float(r[a]) for a in ("cycle_all_n", "cycle_rl_n", "cycle_rl_20n")],
        "wheel stress",
    )
    return dict(
        **z,
        late=metrics["error_500"],
        last_active=metrics["last_active_ms"],
        v15=metrics["v_75"],
        omega15=metrics["omega_75"],
        end_digest=metrics["digest"],
    )


def record(task):
    name, tag, label, path = task
    job = name, label, CASES[tag]
    d, p, info = (run_bound if name == "bound" else run_rule)(job)
    with (path / (tag + "_" + label + ".npz")).open("xb") as f:
        np.savez_compressed(f, **d)
    return row(job, d, p, info)


def compare(path, group):
    a = detail(rows(path / "cases.csv"))
    want = detail(data(group))
    check(set(a) == set(product(CONDITIONS, CASES.values())), "evidence grid")
    out = []
    for tag, k in CASES.items():
        for label in CONDITIONS:
            key = label, k
            verify_row(want[key], a[key])
            d = load_trace(path / (tag + "_" + label + ".npz"))
            out.append(dict(name=tag, label=label, **checks(d, a[key])))
    return out


def generate(name, jobs):
    path = BASE / (name + "_traces")
    path.mkdir(exist_ok=False)
    with ProcessPoolExecutor(jobs) as pool:
        a = list(pool.map(record, product([name], CASES, CONDITIONS, [path])))
    tl.table(path / "cases.csv", a)
    tl.table(path / "summary.csv", compare(path, BASE / (name + "_focus")))


if __name__ == "__main__":
    generate(sys.argv[1], int(sys.argv[2]))
