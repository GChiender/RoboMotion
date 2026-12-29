"""Four-turn replay from initial observations only. Read-only saved G04 preflight."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import FunctionType
import sys
import numpy as np

from core_v03 import fade, idle
from core_v01.__main__ import simulate
from core_v01 import real
from validation import HERE, need, read, write, table, digest, save, utc
from signals import scores, grid, windows
import idle_sweep as prior
import idle_check as ic
import fade_check as fc
import four
import long_chain as ch
import pulse_review
import assess

OUT = HERE / "history"


def segments(d, v, name):
    y = real.yaw(d["imu"][:, 6:10])
    delta = np.degrees((v["yaw"] - v["yaw"][0]) - (y - y[0]))
    k = np.searchsorted(d["board_ns"], d["edges_ns"])
    rows = []
    for i, (b, s) in enumerate(k):
        fin = float(delta[k[i + 1, 0]] if i < 3 else np.median(delta[-25:]))
        rows.append(
            dict(
                version=name,
                window=assess.LABELS[i],
                begin_bias=float(delta[b]),
                return_bias=float(delta[s]),
                end_bias=fin,
                turn_drift=float(delta[s] - delta[b]),
                stop_drift=float(fin - delta[s]),
            )
        )
    return rows


def profiles(d, v, name):
    summary = []
    by_axis = []
    for label, w, (_, mask) in zip(
        assess.LABELS, scores(d, v), windows(d), strict=True
    ):
        stats = assess.frequency_row(name, label, w)
        stats["offset_deg"] = ch.common(w["phase"]["phase_deg"])["offset_deg"]
        summary.append(stats)
        rows, _ = assess.by_axis(
            name,
            label,
            w,
            grid(d["state"][mask]),
            np.c_[v["q"][mask, :12], v["dq"][mask, 12:]],
        )
        by_axis.extend(rows)
    return summary, by_axis


class Trace(fade.Controller):
    def reset(self):
        super().reset()
        self.tick = 0
        self.begin = []
        self.end = []

    def step(self, *args, **kwargs):
        before = self.expiries
        starting = self.anchor_phase is None
        u = super().step(*args, **kwargs)
        if starting and self.anchor_phase is not None:
            self.begin.append(self.tick)
        if self.expiries != before:
            self.end.append(self.tick)
        self.tick += 1
        return u


def compare_age(age):
    d = ch.source(age)
    steps, initial = four.prepare(d)
    hard = simulate(steps, initial, controller=idle.Controller())
    ctl = Trace()
    v = simulate(steps, initial, controller=ctl)
    run, rows = ch.metrics(d, v, "v038", age, None)
    if age == 0:
        need(four.compare_log(hard, "v037"), "hard version")
        save(OUT / "v038.npz", v)
    return dict(
        age=age,
        begin=ctl.begin,
        end=ctl.end,
        exact=all(np.array_equal(v[k], hard[k]) for k in v),
        run=run,
        rows=rows,
    )


def regression():
    def run(module, version):
        checker = FunctionType(
            pulse_review.compare_prior.__code__,
            {**vars(pulse_review), "tc": module, "transient": version},
        )
        return checker()

    return dict(v037=run(ic, idle), v038=run(fc, fade))


def review(cases):
    need([r["age"] for r in cases] == list(ch.ca.OFFSETS), "age coverage")
    ref = read(prior.OUT / "cases.json")
    miss = []
    for row, old in zip(cases, ref, strict=True):
        if row["exact"]:
            need(
                row["run"] == dict(old["run"], version="v038")
                and row["rows"] == [dict(r, version="v038") for r in old["rows"]],
                "contradictory",
            )
        else:
            miss.append(row["age"])
    d = four.data()
    versions = {k: four.load_log(k) for k in four.MODELS}
    with np.load(OUT / "v038.npz", allow_pickle=False) as z:
        versions["v038"] = dict(z)
    win, axes, parts = [], [], []
    averages = {}
    for name, v in versions.items():
        rows, detail = profiles(d, v, name)
        averages[name] = {k: float(np.mean([r[k] for r in rows])) for k in assess.TEST}
        win.extend(rows)
        axes.extend(detail)
        parts.extend(segments(d, v, name))
    summary = dict(
        training_samples=0,
        changed_outputs=miss,
        averages=averages,
        fade_windows=sorted({tuple(x["begin"] + x["end"]) for x in cases}),
        regression=regression(),
    )
    summary["fade_windows"] = [list(r) for r in summary["fade_windows"]]
    return summary, {"各窗": win, "各轴": axes, "偏航分段": parts}


def pins():
    files = [
        Path(__file__).resolve(),
        HERE / "test_history.py",
        HERE / "test_four.py",
        HERE / "four.py",
        HERE / "四段回放",
        ch.OUT / "index.json",
        prior.OUT / "index.json",
        HERE / "short/index.json",
        ic.ROOT / "run.json",
        fc.ROOT / "run.json",
    ]
    return {str(f.relative_to(HERE)): digest(f) for f in files}


def audit(store=False):
    inputs = pins()
    if store:
        OUT.mkdir(exist_ok=False)
        write(OUT / "start.json", dict(inputs=inputs, utc=utc(), training_samples=0))
        with ProcessPoolExecutor(8) as pool:
            data = list(pool.map(compare_age, ch.ca.OFFSETS))
        write(OUT / "cases.json", data)
    else:
        assess.evidence(OUT, read(OUT / "index.json")["files"])
    cases = read(OUT / "cases.json")
    summary, values = review(cases)
    if store:
        write(OUT / "summary.json", summary)
        write(OUT / "tables.json", values)
        for name, rows in values.items():
            table(OUT / ("连续四段" + name + ".csv"), rows)
        write(
            OUT / "index.json",
            dict(end=utc(), files={f.name: digest(f) for f in OUT.iterdir()}),
        )
    need(
        summary == read(OUT / "summary.json") and values == read(OUT / "tables.json"),
        "data report",
    )
    need(inputs == read(OUT / "start.json")["inputs"] == pins(), "source changed")
    return summary


if __name__ == "__main__":
    info = audit(sys.argv[1:] == ["--save"])
    print(
        "four turns",
        info["changed_outputs"],
        info["fade_windows"],
        info["averages"]["v038"],
    )
    print("exact regression", list(info["regression"]))
