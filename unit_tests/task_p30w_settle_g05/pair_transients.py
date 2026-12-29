"""Check the critical physics and 200 Hz packets against aggregate results, 4 s and 10 s tails."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import numpy as np
import independent, full_imu
from last_window import OPTIONS, Gate
from audit_transients import CRITICAL, TOUCH, LIMIT, RIGHT, original, score
from measure import tl
from delay_check import CONDITIONS, delayed
from review import BASE, check, close, rows, load_trace
from guard_review import detail, combine, ident
from heading_repeat import verify_row
from joint_guard import data
from route_probe import measure
from driver_witness import rates

EXAMPLES = {"opposite": CRITICAL, "right": RIGHT, "left": LIMIT, "touch": TOUCH}


def record(job):
    variant, folder, name, label = job
    k = EXAMPLES[name]
    with (
        patch.object(full_imu, "Braked", OPTIONS[variant]),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=Gate)
    v = full_imu.evaluate(k, d, p, info)
    path = folder / (name + "_" + label + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(f, **d)
    return dict(name=name, label=label, **v)


def run(dest, variant, workers):
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        a = list(pool.map(record, product([variant], [dest], EXAMPLES, CONDITIONS)))
    tl.table(dest / "cases.csv", a)


def verify_drift(d, original_run, prolonged_run):
    # The 4s recorder differences raw unwrapped headings. When the 10s
    # trace is cut at 4s, evaluate() differences two target-relative errors.
    t = int(d["off"])
    yaw = np.degrees(np.unwrap(d["yaw"]))
    raw = np.median(yaw[t + 175 : t + 200]) - np.median(yaw[t + 50 : t + 75])
    rel = float(prolonged_run["error"]) - float(prolonged_run["short_error"])
    check(str(raw) == original_run["drift_after_1500_deg"], "raw drift")
    check(str(rel) == prolonged_run["drift_after_1500_deg"], "relative drift")
    close(raw, rel, "drift conventions")


def verify(folder, reference):
    expect = (
        detail(data(BASE / "near_combination")) if reference == "local" else reference
    )
    inputs = original()
    records = rows(folder / "cases.csv")
    check(
        len(records) == 32
        and {(r["name"], r["label"]) for r in records}
        == set(product(EXAMPLES, CONDITIONS)),
        "stress witness count",
    )
    out = []
    for r in records:
        name, label = r["name"], r["label"]
        k = EXAMPLES[name]
        check(ident(r) == (label, k), "motion label")
        a = inputs[(label, k)]
        b = expect[(label, k)]
        verify_row(
            {f: b[f] for f in r if f not in ("name", "drift_after_1500_deg")},
            {f: v for f, v in r.items() if f not in ("name", "drift_after_1500_deg")},
        )
        d = load_trace(folder / (name + "_" + label + ".npz"))
        verify_drift(d, b, r)
        t = int(d["off"])
        n = t + 200
        first = score(d)
        late = measure(k, d)
        check(sha256(d["mit"][:n].tobytes()).hexdigest() == r["mit_hash"], "MIT record")
        check(
            sha256(d["packet"].tobytes()).hexdigest() == r["packet_hash"], "IMU record"
        )
        check(
            np.all(d["request"][t:] == 0) and len(d["request"]) == t + 500,
            "continued input",
        )
        close(first["final"], float(r["final_deg"]), "replay endpoint")
        close(
            [first["peak_heading"], first["peak_body"]],
            [float(r["cycle_psi_dot"]), float(r["cycle_wz"])],
            "velocity",
        )
        close(
            [late["error_75"], late["error_200"]],
            [float(r["short_error"]), float(r["error"])],
            "time windows",
        )
        out.append(
            dict(
                name=name,
                label=label,
                **{
                    f"{stage}_{x}": row[x]
                    for stage, row in (("prior", a), ("candidate", b))
                    for x in "error short_error first_error max_xy cycle_wz cycle_psi_dot wheel pre clips cycle_rl_20n final_peak".split()
                },
                **first,
                late_error=late["error_500"],
                extra_drift=late["delta_4_10"],
                quiet_10=late["quiet_500"],
                trajectory=late["digest"],
            )
        )
    return out


if __name__ == "__main__":
    dest = BASE / sys.argv[1]
    if len(sys.argv) > 2:
        run(dest, "local", int(sys.argv[2]))
    table = verify(dest, "local")
    print(
        "count",
        len(table),
        "late",
        max(abs(r["late_error"]) for r in table),
        "static",
        sum(int(r["quiet_10"]) for r in table),
    )
    if len(sys.argv) > 2:
        tl.table(dest / "summary.csv", table)
