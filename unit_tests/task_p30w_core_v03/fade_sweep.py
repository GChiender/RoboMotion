"""Finite, fixed test of restart continuity. No training, no hardware."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
from core_v03 import settling, idle, fade
from core_v01.__main__ import simulate, ZERO
from validation import HERE, read, write, save, utc, table, digest, need
import long_chain as ch
import pauses
import fade_check as fc
import idle_sweep as prior
import assess

OUT = HERE / "development/fade01"
MODELS = dict(v035=settling.Controller, v037=idle.Controller, v038=fade.Controller)


def plan(kind):
    if kind == "original":
        return list(
            product(
                ("step", "cosine"),
                pauses.RATES,
                (-1, 1),
                (150,),
                (*range(63, 108), 125, 150),
            )
        )
    need(kind == "phase", "unknown plan")
    return list(
        product(("step",), (-1.3, 1.3), (-1, 1), range(151, 174), range(74, 101))
    )


def run_job(job):
    shape, w, sign, n, gap = job
    first = pauses.motion(w, shape)
    steps = (
        [("start", "stand", ZERO)] * 65
        + first[:75]
        + [first[75]] * (n - 150)
        + first[75:]
        + [("wait", "walk", ZERO)] * gap
        + pauses.motion(w * sign, shape)
        + [("end", "stand", ZERO)] * 75
    )
    split = 65 + n + gap
    rows = []
    for name, cls in MODELS.items():
        model = cls()
        v = simulate(steps, {}, controller=model)
        if name == "v035":
            old = v
        else:
            ch.compare(old, v, split)
        speed, rate = [
            float(np.linalg.norm(z)) for z in np.split(v["post_final_qvel"][:6], 2)
        ]
        y = float(np.degrees(np.median(v["yaw"][-25:]) - v["yaw"][split]))
        clips = int(v["saturation"][-1].sum())
        jump = abs(np.diff(v["mit"][split - 1 : split + 150], axis=0))
        row = dict(
            shape=shape,
            w=w,
            sign=sign,
            n=n,
            pause=gap,
            variant=name,
            expired=int(getattr(model, "expiries", 0)),
            second_deg=y,
            clips=clips,
            wheel_limit=int((abs(v["mit"][:, 12:, 1]) >= 15).sum()),
            speed=speed,
            rate=rate,
            jump_leg=float(jump[:, :12, 0].max()),
            jump_wheel=float(jump[:, 12:, 1].max()),
            xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
            tilt=float(
                np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
            ),
            ok=bool(
                not clips
                and speed < 0.03
                and rate < 0.06
                and not np.any(v["accepted"][split - 1])
            ),
        )
        if (not row["ok"] or row["wheel_limit"]) and OUT.is_dir():
            path = OUT / f"{name}-{shape}-{w}-{sign}-{n}-{gap}.npz"
            if not path.exists():
                save(path, v)
        rows.append(row)
    return rows


def describe(group):
    vals = [r["abs_delta"] for r in group]
    return dict(
        n=len(group),
        mean=float(np.mean(vals)),
        q95=float(np.percentile(vals, 95)),
        worst=group[int(np.argmax(vals))],
    )


def results(kind, rows):
    expected = plan(kind)
    need(
        [
            tuple(r[k] for k in ("shape", "w", "sign", "n", "pause", "variant"))
            for r in rows
        ]
        == [(*j, v) for j in expected for v in MODELS],
        "incomplete sweep",
    )
    ref = {
        (r["shape"], r["w"], r["sign"], r["pause"], r["variant"]): r
        for r in read(prior.OUT / "rows.json")
    }
    checked = 0
    if kind == "original":
        for r in rows:
            key = (r["shape"], r["w"], r["sign"], r["pause"], r["variant"])
            if key in ref:
                need(
                    all(
                        r[k] == ref[key][k]
                        for k in (
                            "second_deg",
                            "clips",
                            "wheel_limit",
                            "jump_leg",
                            "jump_wheel",
                            "ok",
                            "expired",
                        )
                    ),
                    "old result",
                )
                checked += 1
        need(checked == len(ref) == 1344, "partial overlap")
    stats = {}
    all_jumps = []
    by_model = {}
    for version in MODELS:
        subset = [r for r in rows if r["variant"] == version]
        jumps = []
        for r, s in zip(subset, subset[1:]):
            if s["pause"] == r["pause"] + 1:
                need(all(r[k] == s[k] for k in ("n", "shape", "w", "sign")), "paired")
                jumps.append(
                    dict(
                        variant=version,
                        shape=r["shape"],
                        w=r["w"],
                        sign=r["sign"],
                        n=r["n"],
                        pause=s["pause"],
                        earlier=r["second_deg"],
                        later=s["second_deg"],
                        abs_delta=abs(s["second_deg"] - r["second_deg"]),
                    )
                )
        span = [r for r in jumps if 75 <= r["pause"] <= 100]
        by_model[version] = span
        stats[version] = dict(
            n=len(subset),
            unhealthy=sum(not r["ok"] for r in subset),
            clips=sum(r["clips"] for r in subset),
            limits=sum(r["wheel_limit"] for r in subset),
            limit_cases=sum(bool(r["wheel_limit"]) for r in subset),
            largest={
                k: max(r[k] for r in subset)
                for k in ("xy", "tilt", "jump_leg", "jump_wheel", "speed", "rate")
            },
            at75=describe([z for z in jumps if z["pause"] == 75]),
            band=describe(span),
            overall=describe(jumps),
        )
        all_jumps.extend(jumps)
    comparison = {}
    for name in ("v035", "v037"):
        before = by_model[name]
        after = by_model["v038"]
        d = [
            b["abs_delta"] - a["abs_delta"] for a, b in zip(before, after, strict=True)
        ]
        comparison[name] = dict(
            lower=sum(z < 0 for z in d),
            higher=sum(z > 0 for z in d),
            same=d.count(0.0),
            largest_increase=max(d),
        )
    return dict(
        original_reproduced=checked, stats=stats, change_to_v038=comparison
    ), all_jumps


def pins():
    fc.config().high().check(fc.ROOT)
    files = [
        Path(__file__).resolve(),
        HERE / "test_fade_sweep.py",
        fc.ROOT / "run.json",
        HERE / "渐退时钟验证.md",
        prior.OUT / "index.json",
        prior.OUT / "rows.json",
        HERE / "pauses.py",
        HERE / "long_chain.py",
    ]
    return {str(f.relative_to(HERE)): digest(f) for f in files}


def run():
    source = pins()
    OUT.mkdir(exist_ok=False)
    write(OUT / "start.json", dict(start=utc(), inputs=source, training_samples=0))
    with ProcessPoolExecutor(16) as p:
        for kind in ("original", "phase"):
            rows = []
            for case in p.map(run_job, plan(kind), chunksize=2):
                rows.extend(case)
                if len(rows) % 864 == 0:
                    print(
                        kind,
                        len(rows),
                        "issues",
                        sum(not r["ok"] for r in rows),
                        "limits",
                        sum(bool(r["wheel_limit"]) for r in rows),
                        flush=True,
                    )
            write(OUT / (kind + ".json"), rows)
            info, records = results(kind, rows)
            write(OUT / (kind + "_report.json"), info)
            table(OUT / (kind + "_jumps.csv"), records)
            table(OUT / (kind + "_trials.csv"), rows)
            print(
                kind,
                [
                    (
                        v,
                        k["unhealthy"],
                        k["limit_cases"],
                        k["band"]["worst"]["abs_delta"],
                    )
                    for v, k in info["stats"].items()
                ],
                flush=True,
            )
    need(source == pins(), "files changed")
    write(
        OUT / "index.json",
        dict(end=utc(), files={f.name: digest(f) for f in OUT.iterdir()}),
    )


def verify():
    assess.evidence(OUT, read(OUT / "index.json")["files"])
    need(pins() == read(OUT / "start.json")["inputs"], "inputs")
    checks = {}
    for kind in ("original", "phase"):
        report, _ = results(kind, read(OUT / (kind + ".json")))
        need(report == read(OUT / (kind + "_report.json")), "incorrect results")
        checks[kind] = report
    return checks


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    for name, stats in verify().items():
        print(name, stats["change_to_v038"])
