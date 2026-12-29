"""Compare a measured rest rule to a mode tag and to a continuous simulation clock."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
from core_v03 import idle, settling
from core_v01.__main__ import simulate, ZERO
from core_v01 import real
from validation import HERE, read, write, save, digest, table, utc, need
import pauses
import long_chain as ch
import assess
import idle_check as ic

OUT = HERE / "development/idle02"
VERSIONS = ("v035", "v037")
DURATIONS = (*range(63, 88), 100, 125, 150)


def params():
    return list(product(("step", "cosine"), pauses.RATES, (-1, 1), DURATIONS))


def compare_pause(job):
    shape, w, sign, n = job
    steps = (
        [("start", "stand", ZERO)] * 65
        + pauses.motion(w, shape)
        + [("wait", "walk", ZERO)] * n
        + pauses.motion(w * sign, shape)
        + [("end", "stand", ZERO)] * 75
    )
    split = 215 + n
    rows = []
    for tag, cls in zip(VERSIONS, (settling.Controller, idle.Controller), strict=True):
        ctl = cls()
        v = simulate(steps, {}, controller=ctl)
        expired = int(getattr(ctl, "expiries", 0))
        if tag == "v035":
            prev = v
        else:
            ch.compare(prev, v, split if expired else len(steps))
        speed, rate = [
            float(np.linalg.norm(z)) for z in np.split(v["post_final_qvel"][:6], 2)
        ]
        clips = int(v["saturation"][-1].sum())
        jump = np.abs(np.diff(v["mit"][split - 1 : split + 150], axis=0))
        item = dict(
            shape=shape,
            w=w,
            sign=sign,
            pause=n,
            variant=tag,
            expired=expired,
            zero=bool(not np.any(v["accepted"][split - 1])),
            clips=clips,
            stop_speed=speed,
            rate=rate,
            ok=bool(not clips and speed < 0.03 and rate < 0.06),
            wheel_limit=int((abs(v["mit"][:, 12:, 1]) >= 15).sum()),
            second_deg=float(np.degrees(np.median(v["yaw"][-25:]) - v["yaw"][split])),
            jump_leg=float(jump[:, :12, 0].max()),
            jump_wheel=float(jump[:, 12:, 1].max()),
            peak_tilt=float(
                np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
            ),
            max_xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        )
        if not item["ok"] and OUT.is_dir():
            item["trace"] = save(OUT / f"{tag}-{shape}-{w}-{sign}-{n}.npz", v)
        rows.append(item)
    return rows


class Observer(idle.Controller):
    def reset(self):
        super().reset()
        self.marks = []
        self.idx = 0

    def step(self, *args, **kwargs):
        prev = self.expiries
        u = super().step(*args, **kwargs)
        if self.expiries != prev:
            self.marks.append(self.idx)
        self.idx += 1
        return u


def chain(age):
    d = ch.source(age)
    cls = Observer()
    v = simulate(
        [("D", "walk", u) for u in d["u"]], real.observed_initial(d), controller=cls
    )
    flags = ch.stand_ticks(d["u"])
    need(len(flags) == 1, "boundary")
    if age == 0:
        with np.load(ch.OUT / "stand.npz") as z:
            ref = dict(z)
    else:
        ref = simulate(
            [("D", "stand" if i in flags else "walk", u) for i, u in enumerate(d["u"])],
            real.observed_initial(d),
            controller=settling.Controller(),
        )
    exact = all(np.array_equal(v[k], ref[k]) for k in v if k != "mode")
    run, rows = ch.metrics(d, v, "v037", age, None)
    if age == 0:
        save(OUT / "continuous.npz", v)
    return dict(age=age, marks=cls.marks, flags=flags, exact=exact, run=run, rows=rows)


def details(rows):
    out = {}
    jumps = []
    for version in VERSIONS:
        data = [r for r in rows if r["variant"] == version]
        for r, s in zip(data, data[1:]):
            if s["pause"] == r["pause"] + 1:
                need(
                    (s["shape"], s["w"], s["sign"]) == (r["shape"], r["w"], r["sign"]),
                    "neighbor",
                )
                jumps.append(
                    dict(
                        variant=version,
                        shape=s["shape"],
                        w=s["w"],
                        sign=s["sign"],
                        pause=s["pause"],
                        abs_delta=abs(s["second_deg"] - r["second_deg"]),
                        earlier=r["second_deg"],
                        later=s["second_deg"],
                    )
                )
        out[version] = dict(
            count=len(data),
            unhealthy=sum(not r["ok"] for r in data),
            zero_failures=sum(not r["zero"] for r in data),
            wheel_hits=sum(r["wheel_limit"] for r in data),
            expired=sum(r["expired"] for r in data),
            delayed=sum(
                version == "v037" and r["pause"] >= 75 and not r["expired"]
                for r in data
            ),
            maxima={
                k: max(r[k] for r in data)
                for k in (
                    "rate",
                    "stop_speed",
                    "jump_leg",
                    "jump_wheel",
                    "peak_tilt",
                    "max_xy",
                )
            },
        )
        for threshold in ("at75", "before", "after"):
            group = [
                j
                for j in jumps
                if j["variant"] == version
                and {
                    "at75": j["pause"] == 75,
                    "before": j["pause"] < 75,
                    "after": j["pause"] > 75,
                }[threshold]
            ]
            out[version][threshold] = dict(
                mean=float(np.mean([r["abs_delta"] for r in group])),
                worst=max(group, key=lambda r: r["abs_delta"]),
            )
    return out, jumps


def summary(rows, cases):
    need(
        [(r["shape"], r["w"], r["sign"], r["pause"], r["variant"]) for r in rows]
        == [(*k, v) for k in params() for v in VERSIONS],
        "case sequence",
    )
    need([r["age"] for r in cases] == list(ch.ca.OFFSETS), "ages")
    prior = read(ch.OUT / "groups.json")
    bad = []
    for item, (_, runs, windows) in zip(cases, prior, strict=True):
        need(item["run"]["ms"] == item["age"] / 1e6, "ms")
        if item["exact"]:
            stand = next(run for run in runs if run["version"] == "stand")
            need(item["run"] == dict(stand, version="v037", stand_tick=None), "modes")
            need(
                item["rows"]
                == [
                    dict(r, version="v037") for r in windows if r["version"] == "stand"
                ],
                "metrics",
            )
        need([r["window"] for r in item["rows"]] == assess.LABELS, "labels")
        for r in item["rows"]:
            ctrl = next(
                z
                for z in windows
                if z["version"] == "v02" and z["window"] == r["window"]
            )
            for key in assess.TEST:
                if not 0 <= r[key] < ctrl[key]:
                    bad.append([item["age"], r["window"], key])
    stats, jumps = details(rows)
    return dict(
        synthetic=stats,
        continuous=dict(
            n=len(cases),
            nominal=cases[0],
            issues=bad,
            mode_mismatch=sum(not r["exact"] for r in cases),
            wrong_mark=sum(r["marks"] != r["flags"] for r in cases),
            unhealthy=sum(not r["run"]["healthy"] for r in cases),
            wheel_limits=sum(r["run"]["wheel_limits"] for r in cases),
        ),
    ), jumps


def pins():
    ic.config().high().check(ic.ROOT)
    return {
        str(p.relative_to(HERE)): digest(p)
        for p in (
            Path(__file__).resolve(),
            HERE / "test_idle_sweep.py",
            ic.ROOT / "run.json",
            HERE / "长停时钟复核.md",
            ch.OUT / "index.json",
            ch.OUT / "groups.json",
        )
    }


def run():
    inputs = pins()
    OUT.mkdir(exist_ok=False)
    write(OUT / "start.json", dict(utc=utc(), inputs=inputs, training_samples=0))
    rows = []
    with ProcessPoolExecutor(10) as p:
        cases = list(p.map(chain, ch.ca.OFFSETS))
        write(OUT / "cases.json", cases)
        print("matches", sum(r["exact"] for r in cases), flush=True)
        for result in p.map(compare_pause, params()):
            rows.extend(result)
            if len(rows) % 336 == 0:
                print(
                    len(rows),
                    "results",
                    sum(not r["ok"] for r in rows),
                    "failures",
                    flush=True,
                )
    write(OUT / "rows.json", rows)
    report, jumps = summary(rows, cases)
    write(OUT / "summary.json", report)
    table(OUT / "长停重启.csv", [dict(r, trace=r.get("trace", "")) for r in rows])
    table(OUT / "相邻等待时长.csv", jumps)
    table(OUT / "连续四段.csv", [r for g in cases for r in g["rows"]])
    need(pins() == inputs, "changed")
    write(
        OUT / "index.json",
        dict(end=utc(), files={f.name: digest(f) for f in OUT.iterdir()}),
    )


def verify():
    assess.evidence(OUT, read(OUT / "index.json")["files"])
    need(pins() == read(OUT / "start.json")["inputs"], "inputs")
    report, _ = summary(read(OUT / "rows.json"), read(OUT / "cases.json"))
    need(report == read(OUT / "summary.json"), "summary")
    if report["continuous"]["nominal"]["exact"]:
        with np.load(OUT / "continuous.npz") as z, np.load(ch.OUT / "stand.npz") as r:
            for k in z:
                if k != "mode":
                    np.testing.assert_array_equal(z[k], r[k])
            need(np.all(z["mode"] == "walk"), "mode")
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    result = verify()
    print({k: v for k, v in result["continuous"].items() if k != "nominal"})
    print(result["synthetic"])
