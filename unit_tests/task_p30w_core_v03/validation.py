"""Frozen analytic acceptance. Old input manifests are read-only, each report is exclusive."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
from core_v01 import real, scenes
from core_v01.__main__ import simulate, experiment
from core_v02 import rooms
from core_v03 import controller
from gate import qualify, flat_cases
from signals import (
    HERE,
    BASE,
    OLD,
    PAIRS,
    digest,
    archive,
    recording,
    reference,
    summarize,
    need,
)
from dev import write, describe
from diagnostic import slow

V3 = Path(controller.__file__).parent
ROOT = HERE.parents[1]
DEST = HERE / "validation"
DEV = HERE / "development"


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(file):
    return json.loads(file.read_text())


def table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    paths = [
        *sorted(V3.glob("*.py")),
        *sorted(V3.glob("*.json")),
        V3 / "sim",
        *[
            HERE / k
            for k in (
                "计划.md",
                "锁版规则.md",
                "build.py",
                "trim.py",
                "signals.py",
                "gate.py",
                "diagnostic.py",
                "validation.py",
                "stress.py",
                "dev.py",
                "pilot.py",
                "transition.py",
                "preflight.log",
            )
        ],
        DEV / "sw04/switch.json",
        DEV / "r15/full.json",
        DEV / "r01/old.json",
        DEV / "d25/finished.json",
        BASE / "run.json",
        OLD / "metrics.json",
    ]
    return dict(
        files={str(p.relative_to(ROOT)): digest(p) for p in paths},
        plant=rooms.versions(False),
    )


def locked():
    manifest = read(DEST / "lock.json")
    need(manifest["inputs"] == inputs(), "sources changed")
    return manifest


def check_dev():
    for stage in ("r15", "sw04", "d25"):
        meta = read(DEV / stage / "run.json")["files"]
        for key, expected in meta.items():
            path = V3 / key if (V3 / key).exists() else HERE / key
            need(
                digest(path) == expected and digest(DEV / stage / key) == expected, key
            )
    area = read(DEV / "r15/full.json")
    need(
        len(area) == 112 and len([r for r in area if r["kind"] == "spin"]) == 72,
        "stress count",
    )
    need(
        all(
            r["clips"] == 0 and r["stop"][0] < 0.03 and r["stop"][1] < 0.06
            for r in area
        ),
        "stress",
    )
    changes = [x for x in read(DEV / "sw04/switch.json") if x["stage"] == "full"]
    need(
        len(changes) == 24
        and all(
            r["clips"] == 0 and r["speed"] < 0.03 and r["rate"] < 0.06 for r in changes
        ),
        "switches",
    )
    fmt = lambda a: {
        "n": len(a),
        "mean_peak_xy": float(np.mean(a)),
        "worst_peak_xy": max(a),
    }
    spin = {
        key: fmt([r["xy"] for r in read(DEV / path) if r["kind"] == "spin"])
        for key, path in (("old", "r01/old.json"), ("full", "r15/full.json"))
    }
    return dict(
        spin=spin, changes=24, shaped_axes=sum(sum(r["shaped"]) for r in changes)
    )


def seal():
    # No reading of the second pair here.
    precheck = check_dev()
    previous = read(BASE / "run.json")
    for name, sha in previous["source"].items():
        need(digest(ROOT / name) == sha, name)
    need(
        "Ran 23 tests" in (HERE / "preflight.log").read_text()
        and (HERE / "preflight.log").read_text().rstrip().endswith("OK"),
        "test suite",
    )
    manifest = dict(
        utc=utc(),
        inputs=inputs(),
        precheck=precheck,
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        training_samples=0,
        hardware_output=False,
        fit="D04-D05",
        verification="D06-D07 same session, historical development",
    )
    DEST.mkdir(exist_ok=False)
    write(DEST / "lock.json", manifest)
    print("frozen", digest(DEST / "lock.json"), precheck)


def save(path, v):
    with path.open("xb") as f:
        np.savez_compressed(f, **v)
    return digest(path)


def paired():
    locked()
    folder = DEST / "turns"
    folder.mkdir(exist_ok=False)
    raw = real.checked(real.MEASURED, real.SHA)
    groups = {}
    for i, (key, labels) in enumerate(PAIRS.items()):
        d = recording(key)
        native, clock = real.window(raw, i)
        for name, values in native.items():
            np.testing.assert_array_equal(d[name], values)
        old = reference(key)
        steps = [(labels, "walk", v) for v in d["u"]]
        ctl = controller.Controller()
        v = simulate(steps, real.observed_initial(d), controller=ctl)
        for name in ("t_ns", "command", "accepted", "axes"):
            np.testing.assert_array_equal(v[name], old[name])
        for name in ("base", "velocity", "q", "dq", "observation"):
            np.testing.assert_array_equal(v[name][0], old[name][0])
        need(np.array_equal(v["mit"][:, :, 5], old["mit"][:, :, 5]), "motor limits")
        need(np.array_equal(v["mit"][:, :, 3:5], old["mit"][:, :, 3:5]), "gains")
        a, b = summarize(d, old), summarize(d, v)
        if i == 0:
            with np.load(DEV / "d25/full.npz", allow_pickle=False) as ref:
                for name in set(ref.files) - {"label"}:
                    np.testing.assert_array_equal(v[name], ref[name])
        factory = real.score(d, d["factory_sim"])
        actual = real.motion_events(d, d["measured_yaw_rad"], d["imu"][:, 5])
        sha = save(folder / f"{labels}.npz", v)
        groups[labels] = dict(
            source_sha256=digest(OLD / (key + ".npz")),
            file_sha256=sha,
            version02=a,
            version03=b,
            factory=factory,
            issues=qualify(a, b),
            native=clock,
            actual_events=actual,
            position_governor=ctl.shaped_positions.tolist(),
        )
        write(folder / (labels + ".json"), groups[labels])
        print(labels, "issues", qualify(a, b))
        describe("v02", a)
        describe("v03", b)
    write(folder / "aborted_C.json", slow())
    locked()
    write(
        folder / "summary.json",
        dict(
            end=utc(),
            native_sha256=real.SHA,
            files={x.name: digest(x) for x in folder.iterdir()},
            issues={k: v["issues"] for k, v in groups.items()},
        ),
    )


def main():
    {
        "seal": seal,
        "paired": paired,
        "compatibility": compatibility,
        "rooms": rooms_check,
        "finish": finish,
    }[sys.argv[1]]()


def flat(job):
    key, cmd, duration = job
    out = DEST / "compatibility"
    ctl = controller.Controller()
    if key.startswith("B"):
        old = archive(key + ".npz")
        base = OLD.parents[1] / "translate/v01"
        path = base / "metrics.json"
        need(
            digest(path)
            == "3338ba4bba007940a837923393c10dac102b14c9322de46e20499c917ed6f282",
            "B manifest",
        )
        d = real.checked(base / (key + ".npz"), read(path)["rows"][key]["sha256"])
        steps = [(key, "walk", z) for z in d["u"]]
        v = simulate(steps, real.observed_initial(d), controller=ctl)
    elif key in ("stand", "posture"):
        v = simulate(*experiment(key), controller=ctl)
        old = simulate(*experiment(key), controller=controller.Base())
    else:
        v = simulate(*experiment("custom", cmd, duration), controller=ctl)
        old = archive(key + ".npz")
    for name in ("accepted", "command", "t_ns", "axes"):
        np.testing.assert_array_equal(v[name], old[name])
    exact = all(
        np.array_equal(v[n], old[n])
        for n in (
            "q",
            "dq",
            "base",
            "velocity",
            "mit",
            "saturation",
            "observation",
            "post_final_qvel",
            "post_final_qpos",
        )
    )
    stop = v["post_final_qvel"]
    radius = pct = None
    if duration == 5.0 and cmd[2]:
        k = np.flatnonzero(v["label"] == "custom")[100:]
        x, y = v["base"][k, :2].T
        a, b, c = np.linalg.lstsq(
            np.c_[2 * x, 2 * y, np.ones_like(x)], x * x + y * y, rcond=None
        )[0]
        radius = float(np.sqrt(a * a + b * b + c))
        pct = (radius / abs(cmd[0] / cmd[2]) - 1) * 100
    rest = bool(np.linalg.norm(stop[:3]) < 0.03 and np.linalg.norm(stop[3:6]) < 0.06)
    identical = key not in ("ccw", "cw")
    ok = (
        (not identical or exact)
        and (rest or key.startswith("B"))
        and not v["saturation"][-1].sum()
    )
    return dict(
        case=key,
        n=len(v["q"]),
        exact=exact,
        clips=int(v["saturation"][-1].sum()),
        stop=rest if not key.startswith("B") else None,
        vx=cmd[0],
        vy=cmd[1],
        wz=cmd[2],
        duration=duration,
        fit_m=radius,
        radius_delta_percent=pct,
        ok=ok,
        position_governor=int(ctl.shaped_positions.sum()),
        sha256=save(out / (key + ".npz"), v),
    )


def compatibility():
    locked()
    folder = DEST / "compatibility"
    folder.mkdir(exist_ok=False)
    jobs = flat_cases() + [
        (n, (0.0, 0.0, 0.0), None)
        for n in ["stand", "posture", *[f"B{i:02d}" for i in range(1, 9)]]
    ]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(flat, jobs))
    table(folder / "flat.csv", rows)
    angles = [
        abs(q["radius_delta_percent"])
        for q in rows
        if q["radius_delta_percent"] is not None
    ]
    summary = dict(
        utc=utc(),
        n=len(rows),
        identical=sum(q["exact"] for q in rows),
        arcs=len(angles),
        radius_pct=[float(np.median(angles)), max(angles)],
        issues=[q["case"] for q in rows if not q["ok"]],
        sha256=digest(folder / "flat.csv"),
    )
    locked()
    write(folder / "summary.json", summary)
    print(summary)


def room_run(job):
    site, room, action = job
    ctl = controller.Controller()
    row, a = rooms.exercise(site, room, action, controller=ctl)
    row.update(
        sha256=save(DEST / "rooms" / f"{site}_{action}.npz", a),
        position_governor=int(ctl.shaped_positions.sum()),
    )
    return row


def rooms_check():
    locked()
    folder = DEST / "rooms"
    folder.mkdir(exist_ok=False)
    areas = scenes.layouts()
    need(len(areas) == 34 and len(rooms.ACTIONS) == 10, "layout")
    inp = [(s, areas[s], a) for s, a in rooms.cases()]
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(room_run, inp):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(utc(), len(rows), row["site"], flush=True)
    table(folder / "rooms.csv", rows)
    bad = [
        (r["site"], r["action"])
        for r in rows
        if r["result"] != "stopped"
        or r["contact"] is not None
        or r["clipped_axis_steps"]
    ]
    summary = dict(
        utc=utc(),
        n=len(rows),
        count=len(areas),
        issues=bad,
        clips=sum(int(r["clipped_axis_steps"]) for r in rows),
        frames=sum(r["steps"] for r in rows),
        contacts=sum(r["contact"] is not None for r in rows),
        governor=sum(r["position_governor"] for r in rows),
        minimum_clearance_m=float(min(r["clearance_m"] for r in rows)),
        sha256=digest(folder / "rooms.csv"),
    )
    locked()
    write(folder / "summary.json", summary)
    print(summary)


def check_all():
    locked()
    groups = read(DEST / "turns/summary.json")
    for k, sha in groups["files"].items():
        need(digest(DEST / "turns" / k) == sha, "changed turns")
    need(set(groups["issues"]) == set(PAIRS.values()), "pairs")
    notes = {k: v for k, v in groups["issues"].items() if v}
    for key, table_name, n in (
        ("rooms", "rooms.csv", 340),
        ("compatibility", "flat.csv", 72),
    ):
        folder = DEST / key
        summary = read(folder / "summary.json")
        need(digest(folder / table_name) == summary["sha256"], "changed table")
        with (folder / table_name).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        need(len(rows) == n == summary["n"], "missing")
        names = set()
        for row in rows:
            name = row.get("case") or row["site"] + "_" + row["action"]
            need(
                name not in names and digest(folder / (name + ".npz")) == row["sha256"],
                "trace mismatch",
            )
            names.add(name)
        if summary["issues"]:
            notes[key] = summary["issues"]
    return notes


def finish():
    issues = check_all()
    result = dict(
        utc=utc(),
        issues=issues,
        qualified=not issues,
        hashes={
            str(k.relative_to(DEST)): digest(k)
            for k in (DEST / "lock.json", *sorted(DEST.glob("*/summary.json")))
        },
    )
    write(DEST / "result.json", result)
    print(result)


if __name__ == "__main__":
    main()
