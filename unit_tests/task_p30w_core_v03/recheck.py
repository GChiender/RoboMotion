"""V0.3.1 analytic regression. Original V0.3 acceptance, including its failure, stays sealed."""

import csv
from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from core_v01 import real
from core_v01.__main__ import simulate
from core_v03.controller import Base
from core_v03.continuous import Controller
import validation as original
from validation import (
    HERE,
    DEV,
    ROOT,
    utc,
    read,
    save,
    digest,
    need,
    write,
    describe,
    PAIRS,
    OLD,
    recording,
    reference,
    summarize,
    qualify,
)
import pauses

OUT = HERE / "continuity"
PAUSE = DEV / "pause04"
STAGES = {"rooms": "rooms.csv", "compatibility": "flat.csv"}


def private(name):
    label = "_v031_" + name
    spec = importlib.util.spec_from_file_location(label, HERE / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    sys.modules[label] = obj
    spec.loader.exec_module(obj)
    return obj


def manifest():
    paths = [
        *pauses.FILES,
        Path(__file__).resolve(),
        HERE / "test_continuity.py",
        HERE / "precheck31-guard.log",
        original.DEST / "result.json",
        original.DEST / "lock.json",
        *[
            p
            for num in ("01", "02", "03", "04")
            for p in (DEV / ("pause" + num)).glob("*.json")
        ],
    ]
    return dict(
        parent=original.inputs(),
        files={str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)},
    )


def confirmed_parent():
    original.locked()
    original.check_dev()
    prior = read(original.DEST / "result.json")
    expected = {"D06-D07": ["1.wheel"]}
    need(
        not prior["qualified"] and prior["issues"] == original.check_all() == expected,
        "previous evidence",
    )
    for key, sha in prior["hashes"].items():
        need(digest(original.DEST / key) == sha, "old seal")
    for name, sha in read(original.BASE / "run.json")["source"].items():
        need(digest(ROOT / name) == sha, name)


def pause_summary():
    raw = read(PAUSE / "run.json")
    need(
        raw["inputs"] == original.inputs()
        and raw["source"] == pauses.source()
        and raw["stage"] == "new",
        "pause code",
    )
    for file in pauses.FILES:
        need(digest(PAUSE / file.name) == digest(file), "changed pause source")
    for suffix, count in (("01", 128), ("02", 0), ("03", 16), ("04", 0)):
        path = DEV / ("pause" + suffix)
        summary = read(path / "summary.json")
        need(
            digest(path / "pauses.json") == summary["sha256"]
            and len(summary["issues"]) == count,
            "pause record " + suffix,
        )
        data = read(path / "pauses.json")
        need(len(data) == len(pauses.PARAM) == summary["n"] == 576, "pause count")
        for i, (row, (shape, yaw, reverse, ticks)) in enumerate(
            zip(data, pauses.PARAM, strict=True)
        ):
            need(
                (row["id"], row["shape"], row["w"], row["switch"], row["pause"])
                == (i, shape, yaw, reverse == -1, ticks),
                "pause design",
            )
            need((i in summary["issues"]) == (not row["ok"]), "pause score")
    need(
        all(
            row["ok"]
            and not row["clips"]
            and row["speed"] < 0.03
            and row["rate"] < 0.06
            and row["zero_speed_before_next"]
            and row["leg_neutral"]
            for row in data
        ),
        "restart",
    )
    return dict(
        n=len(data),
        worst={
            key: max(r[key] for r in data)
            for key in (
                "speed",
                "rate",
                "xy",
                "peak_tilt",
                "max_calf_change",
                "jump_leg",
                "jump_wheel",
            )
        },
        adjusted_cases=sum(sum(r["calf_adjustments"]) > 0 for r in data),
        axis_steps=np.sum([r["calf_adjustments"] for r in data], 0).tolist(),
    )


def seal():
    confirmed_parent()
    summary = pause_summary()
    text = (HERE / "precheck31-guard.log").read_text()
    need("Ran 31 tests" in text and text.rstrip().endswith("OK"), "unit tests")
    OUT.mkdir(exist_ok=False)
    record = dict(
        utc=utc(),
        inputs=manifest(),
        pauses=summary,
        fit="D04-D05",
        regression="D04-D07 reused historical development; no independent holdout",
        training_samples=0,
        hardware_output=False,
    )
    write(OUT / "lock.json", record)
    print(digest(OUT / "lock.json"), summary)


def locked():
    meta = read(OUT / "lock.json")
    need(meta["inputs"] == manifest(), "changed V031 inputs")
    return meta


def import_runner():
    # Isolate the original validation functions so that even the old output
    # directory variable cannot be changed in the original module.
    runner = private("validation")
    runner.controller = SimpleNamespace(Controller=Controller, Base=Base)
    runner.DEST = OUT
    runner.locked = locked
    return runner


def paired():
    locked()
    folder = OUT / "turns"
    folder.mkdir(exist_ok=False)
    raw = real.checked(real.MEASURED, real.SHA)
    errors = {}
    for i, (key, label) in enumerate(PAIRS.items()):
        d = recording(key)
        native, clock = real.window(raw, i)
        for name, values in native.items():
            np.testing.assert_array_equal(d[name], values)
        steps = [(label, "walk", v) for v in d["u"]]
        ctl = Controller()
        sim = simulate(steps, real.observed_initial(d), controller=ctl)
        old = reference(key)
        for name in ("t_ns", "command", "accepted", "axes"):
            np.testing.assert_array_equal(sim[name], old[name])
        for name in ("base", "velocity", "q", "dq", "observation"):
            np.testing.assert_array_equal(sim[name][0], old[name][0])
        np.testing.assert_array_equal(sim["mit"][:, :, 2:], old["mit"][:, :, 2:])
        start, turn = [
            int(np.flatnonzero(sign * d["u"][:, 2] > 0)[0]) for sign in (1, -1)
        ]
        with np.load(
            original.DEST / "turns" / (label + ".npz"), allow_pickle=False
        ) as earlier:
            fields = ("q", "dq", "mit", "base", "velocity", "observation", "saturation")
            for k in fields:
                np.testing.assert_array_equal(
                    sim[k][: turn + 22], earlier[k][: turn + 22]
                )
            previous = summarize(d, earlier)
        baseline, current = summarize(d, old), summarize(d, sim)
        errors[label] = qualify(baseline, current)
        meta = dict(
            source_sha256=digest(OLD / (key + ".npz")),
            file_sha256=save(folder / (label + ".npz"), sim),
            version02=baseline,
            version03=previous,
            version031=current,
            issues=errors[label],
            native=clock,
            starts=[start, turn],
            position_governor=ctl.shaped_positions.tolist(),
            max_calf_change=ctl.max_calf_change,
            calf_adjustments=ctl.calf_adjustments.tolist(),
        )
        write(folder / (label + ".json"), meta)
        print(label, errors[label], meta["calf_adjustments"], meta["max_calf_change"])
        describe("v031", current)
    locked()
    write(
        folder / "summary.json",
        dict(
            end=utc(),
            native_sha256=real.SHA,
            files={x.name: digest(x) for x in folder.iterdir()},
            issues=errors,
        ),
    )


def stress_check():
    locked()
    folder = OUT / "coverage"
    folder.mkdir(exist_ok=False)
    stress = private("stress")
    switch = private("transition")
    stress.Controller = switch.Controller = Controller
    jobs = [(folder, "full", i, *job) for i, job in enumerate(stress.cases(True))]
    changes = [
        (folder, "full", kind, w)
        for kind in ("arc", "cross", "reverse", "slow")
        for w in (0.18, -0.18, 0.36, -0.36, 1.3, -1.3)
    ]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(stress.measure, jobs))
        switches = list(pool.map(switch.change, changes))
    write(folder / "stress.json", rows)
    write(folder / "switch.json", switches)
    same = [
        rows == read(DEV / "r15/full.json"),
        switches == [r for r in read(DEV / "sw04/switch.json") if r["stage"] == "full"],
    ]
    issues = failures(rows, switches)
    locked()
    stats = dict(
        n=len(rows),
        switches=len(switches),
        same_as_v03=same,
        shaped=sum(sum(r.get("shaped", [])) for r in switches),
        utc=utc(),
        issues=issues,
        files={p.name: digest(p) for p in folder.iterdir()},
    )
    print({k: v for k, v in stats.items() if k != "files"})
    write(folder / "summary.json", stats)


def failures(rows, switches):
    need(
        len(rows) == 112
        and len(switches) == 24
        and sum(r["kind"] == "spin" for r in rows) == 72,
        "case list",
    )
    bad = [
        r["id"]
        for r in rows
        if "fail" in r
        or r["clips"]
        or not (r["stop"][0] < 0.03 and r["stop"][1] < 0.06)
    ]
    bad.extend(
        [
            str((r["kind"], r["w"]))
            for r in switches
            if "error" in r
            or r["clips"]
            or not (r["speed"] < 0.03 and r["rate"] < 0.06)
        ]
    )
    return bad


def results():
    confirmed_parent()
    need(pause_summary() == locked()["pauses"], "pause findings")
    notes = import_runner().check_all()
    for section, table in STAGES.items():
        with (OUT / section / table).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if section == "rooms":
                    ok = (
                        row["result"] == "stopped"
                        and not row["contact"]
                        and int(row["clipped_axis_steps"]) == 0
                    )
                else:
                    ok = row["ok"] == "True" and int(row["clips"]) == 0
                if not ok:
                    notes.setdefault(section, []).append(row.get("case") or row["site"])
    for k, label in PAIRS.items():
        meta = read(OUT / "turns" / (label + ".json"))
        d = recording(k)
        v = real.checked(OUT / "turns" / (label + ".npz"), meta["file_sha256"])
        a, b = summarize(d, reference(k)), summarize(d, v)
        need(
            a == meta["version02"]
            and b == meta["version031"]
            and qualify(a, b) == meta["issues"],
            "pair rescore",
        )
        if qualify(a, b):
            notes[label] = qualify(a, b)
    folder = OUT / "coverage"
    summary = read(folder / "summary.json")
    for name, sha in summary["files"].items():
        need(digest(folder / name) == sha, "stress record")
    items = failures(read(folder / "stress.json"), read(folder / "switch.json"))
    need(items == summary["issues"], "stress findings")
    if items:
        notes["coverage"] = items
    return notes


def receipt():
    return {
        str(f.relative_to(OUT)): digest(f)
        for f in (OUT / "lock.json", *sorted(OUT.glob("*/summary.json")))
    }


def finish():
    issues = results()
    result = dict(utc=utc(), qualified=not issues, issues=issues, hashes=receipt())
    write(OUT / "result.json", result)
    print(result)


def passed():
    result = read(OUT / "result.json")
    need(
        result["hashes"] == receipt()
        and not results()
        and result["qualified"]
        and not result["issues"],
        "analytic prerequisites",
    )
    return digest(OUT / "result.json")


def main():
    v = import_runner()
    f = {
        "seal": seal,
        "paired": paired,
        "compatibility": v.compatibility,
        "rooms": v.rooms_check,
        "coverage": stress_check,
        "finish": finish,
        "verify": lambda: print(passed()),
    }[sys.argv[1]]
    f()


if __name__ == "__main__":
    main()
