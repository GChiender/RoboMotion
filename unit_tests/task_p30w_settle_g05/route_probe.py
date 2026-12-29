"""Check old and candidate origins, forces, settling and all 16 actuators over 10 seconds of zero input."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
import numpy as np
import heading_total as h
from heading_total import ROOT, BASE, DT, tl, sim, check
from net_review import EXAMPLES, ID, trace
from net_candidate import TickRoute, CASE
from review import key, load_trace, rows, close, compare, select
from settled_spin import paired
from same_plan import execute
from net_terminal import Stop

NEIGHBOR = (-1, 0.9, -1.3, 181, 1, 15)
CASES = EXAMPLES + [CASE, NEIGHBOR]
SAMPLES = {
    "request": (),
    "reference": (),
    "accepted": (),
    "yaw": (),
    "pos": (3,),
    "gyro": (3,),
    "down": (3,),
    "mit": (16, 6),
    "pre": (4,),
    "clips": (16,),
    "body": (10,),
    "normal": (4,),
}


def stride(name):
    return 40 if name in ("normal", "body") else 1


def coverage(d, k, tail):
    t = k + tail
    for n, shape in SAMPLES.items():
        a = d[n]
        check(
            a.shape == (stride(n) * t, *shape) and np.isfinite(a).all(),
            ("timing/finite", n),
        )
    check(
        not d["request"][k:].any()
        and d["request"][k - 1] != 0
        and not d["reference"][k:].any(),
        "changed zero tail",
    )
    check(
        np.all(d["normal"] >= 0)
        and not d["clips"].any()
        and np.max(abs(d["mit"][:, 12:, 1])) < 15
        and np.max(abs(d["pre"])) < 15,
        "actuator or contact",
    )
    close(d["body"][29:-11:40, 3:6], d["gyro"][1:], "5ms age")
    return True


def prefix(d, n):
    return {name: d[name][: stride(name) * n] for name in SAMPLES}


def equal(a, b, n):
    hsh = sha256()
    for name, x in prefix(a, n).items():
        y = b[name][: stride(name) * n]
        check(
            x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
            ("prefix", name),
        )
        hsh.update(name.encode())
        hsh.update(x.tobytes())
    return hsh.hexdigest()


def compare_origin(a, b):
    j = int(a["start"])
    check(0 < j == int(b["start"]), "restart changed")
    return equal(a, b, j)


def metrics(d, k, tail, target):
    n = k + tail
    check(tail >= 25 and n <= len(d["yaw"]), "wrong interval")
    b = d["body"][40 * (n - 25) : 40 * n]
    check(b.shape == (1000, 10), "bad settle slice")
    v, w = (np.linalg.norm(c, axis=1).max() for c in np.split(b[:, :6], 2, axis=1))
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]) - target)
    return dict(
        error=np.median(y[n - 25 : n]),
        spread=np.ptp(y[n - 25 : n]),
        v=v,
        omega=w,
        quiet=int(v < 0.03 and w < 0.06),
    )


def motion(k, route, controller=h.Braked, tail=500, layout=None):
    s, mu, r, n, g, m = k
    info = {}
    with h.setup(info, layout, tail):
        w = sim.warm(mu, [], controller)
        a = route(r, n, g, m, s, w.controller)
        rec = sim.Recorder(w, 4 * n + g + 5 * m + 400 + tail)
        while a.status == "running":
            z = a.next(len(rec.data), w.gyro, w.down)
            if a.status == "running":
                rec.tick(z)
        check(a.status == "released" and len(rec.data) == a.off, "abnormal motion")
        for _ in range(tail):
            rec.tick(0.0, True)
        d = rec.finish()
    coverage(d, a.off, tail)
    return (
        dict(
            **d,
            start=np.asarray(a.start),
            off=np.asarray(a.off),
            waypoint=np.asarray(a.waypoint),
        ),
        a,
        info,
    )


def add_probe(k, route, path, save=True):
    d, a, info = motion(k, route)
    name = "_".join(map(str, k)) + ".npz"
    if save:
        with (path / name).open("xb") as f:
            np.savez_compressed(f, **d)
    short = prefix(d, a.off + 200)
    raw = h.score(short, a)
    out = dict(zip(ID.split(), k, strict=True), **raw)
    out.update(
        status=a.status,
        zero_ticks=200,
        mit_hash=sha256(short["mit"].tobytes()).hexdigest(),
        budget_projection=info["budget_projection"],
        demand=info["demand"],
        allocated=info["allocated"],
        drift_after_1500_deg=raw["error"] - raw["short_error"],
        range_last500_deg=np.ptp(np.degrees(np.unwrap(short["yaw"]))[-25:]),
        pitch_projections=a.controller.pitch_projections,
        max_pitch_adjustment=a.controller.max_pitch_adjustment,
    )
    out["failed"] = int(not h.success(out))
    extended = measure(k, d)
    extended.update(source_4s=out["mit_hash"])
    return out, extended


def measure(k, d):
    s, mu, r, n, g, m = k
    j, a, q = (int(d[x]) for x in ("start", "waypoint", "off"))
    coverage(d, q, 500)
    check(j - a == g and q > j and 0 < a < 4 * n, "invalid ticks")
    target = (n + s * m) * r * DT
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    f = d["normal"]
    p = d["body"]
    post = 40 * q
    jlast = np.flatnonzero(
        (np.linalg.norm(p[post:, :3], axis=1) >= 0.03)
        | (np.linalg.norm(p[post:, 3:6], axis=1) >= 0.06)
    )
    info = dict(
        zip(ID.split(), k, strict=True),
        target=np.degrees(target),
        first_s=a * DT,
        active_s=(q - j) * DT,
        at_zero=y[q] - np.degrees(target),
        peak_first_480=np.max(abs(y[q : q + 25] - y[q])),
        last_active_ms=0 if not len(jlast) else (jlast[-1] + 1) * 0.5,
        tail_4_10_peak=np.max(abs(y[q + 200 :] - np.median(y[q + 175 : q + 200]))),
        last10_path_m=np.linalg.norm(np.diff(d["pos"][q:, :2], axis=0), axis=1).sum(),
        full_steps=len(p),
        digest=equal(d, d, len(d["yaw"])),
    )
    for t in [75, 200, 500]:
        for metric, val in metrics(d, q, t, target).items():
            info[metric + "_" + str(t)] = val
    info["delta_4_10"] = info["error_500"] - info["error_200"]
    return info


def compact(d):
    return dict(
        **prefix(d, int(d["off"]) + 200),
        **{n: d[n] for n in ("start", "off", "waypoint")},
    )


def run_case(job):
    path, route, k = job
    out, extended = add_probe(k, route, path)
    return out, extended


def relative_case(job):
    path, k = job
    prev = ("waypoint", *k[1:])
    original = execute(prev, *paired(), out=path)
    a = load_trace(path / ("_".join(map(str, prev)) + ".npz"))
    b = load_trace(path / ("_".join(map(str, k)) + ".npz"))
    return dict(
        zip(ID.split(), k, strict=True),
        common_sha=compare_origin(a, b),
        prior_mit=original["mit_hash"],
        prior_error=original["error"],
        total=original["error"] + original["pause_deg"] + original["first_error"],
    )


def simulate_end(folder, workers, route):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as p:
        values = list(p.map(run_case, [(folder, route, k) for k in CASES]))
        tl.table(folder / "examples.csv", [a for a, b in values])
        tl.table(folder / "long.csv", [b for a, b in values])
        for x, y in values:
            print(
                *[x[a] for a in ID.split()],
                x["failed"],
                *[
                    round(float(y[n]), 5)
                    for n in ("error_75", "error_200", "error_500", "delta_4_10")
                ],
                y["quiet_500"],
            )
        old = list(p.map(relative_case, [(folder, k) for k in CASES if k[0] == 1]))
        tl.table(folder / "origin.csv", old)


def check_end(folder, registry, old):
    small = select(rows(folder / "examples.csv"), ID, CASES)
    long = select(rows(folder / "long.csv"), ID, CASES)
    origin = select(rows(folder / "origin.csv"), ID, [k for k in CASES if k[0] == 1])
    for k, r in small.items():
        b = registry[k]
        check(b.keys() == r.keys(), "changed measurements")
        for n in r:
            if n in ("drift_after_1500_deg", "range_last500_deg"):
                close(float(r[n]), float(b[n]), n)
            else:
                check(b[n] == r[n], ("4 s repeat", k, n))
        d = load_trace(folder / ("_".join(k) + ".npz"))
        trace(r, compact(d))
        a = measure((int(k[0]), float(k[1]), float(k[2]), *map(int, k[3:])), d)
        check(
            long[k]
            == {**{i: str(x) for i, x in a.items()}, "source_4s": r["mit_hash"]},
            "10 s follow-up",
        )
        for name, ref in [("error_75", "short_error"), ("error_200", "error")]:
            close(float(long[k][name]), float(r[ref]), "4 s and 10 s origin")
        check(long[k]["quiet_500"] == "1", "10 s tail")
        if k in origin:
            prev = ("waypoint", *k[1:])
            c = load_trace(folder / ("_".join(prev) + ".npz"))
            check(
                compare_origin(c, d) == origin[k]["common_sha"]
                and origin[k]["prior_mit"]
                == old[prev]["mit_hash"]
                == sha256(c["mit"].tobytes()).hexdigest(),
                "relative predecessor",
            )
            compare(
                origin[k],
                prior_error=float(old[prev]["error"]),
                total=float(old[prev]["first_error"])
                + float(old[prev]["pause_deg"])
                + float(old[prev]["error"]),
            )
    return dict(
        repeated=len(small),
        origins=len(origin),
        physics_steps=sum(int(r["full_steps"]) for r in long.values()),
        drift_4_10=max(abs(float(r["delta_4_10"])) for r in long.values()),
        max_error_10=max(abs(float(r["error_500"])) for r in long.values()),
        over_two_10=sum(abs(float(r["error_500"])) > 2 for r in long.values()),
    )


if __name__ == "__main__":
    from net_stop import StopRoute

    simulate_end(ROOT / sys.argv[1], int(sys.argv[2]), StopRoute)
