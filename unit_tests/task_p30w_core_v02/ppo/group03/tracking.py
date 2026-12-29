"""Separate command offsets from changes in tracking error using recorded signals."""

import csv
import json
import sys
import numpy as np

from core_v01 import real
from group02.run import ensure
from group03.cadence import ROOT, FINAL, grid, window

PATH = ROOT / "D04-D07指令与反馈.csv"


def split(real_target, sim_target, real_feedback, sim_feedback):
    signals = (real_target, sim_target, real_feedback, sim_feedback)
    ensure(
        real_target.ndim == 1
        and real_target.size
        and all(v.shape == real_target.shape and np.isfinite(v).all() for v in signals),
        "inconsistent samples",
    )
    feedback = sim_feedback - real_feedback
    difference = (sim_feedback - sim_target) - (real_feedback - real_target)
    command = sim_target - real_target
    np.testing.assert_allclose(command + difference, feedback, rtol=0, atol=1e-12)
    ensure(
        abs(np.mean(feedback**2) - (np.mean(feedback) ** 2 + np.var(feedback))) < 1e-10,
        "mse",
    )
    return dict(
        real_target=real_target.mean(),
        sim_target=sim_target.mean(),
        target_bias=command.mean(),
        real_feedback=real_feedback.mean(),
        sim_feedback=sim_feedback.mean(),
        feedback_bias=feedback.mean(),
        tracking_bias_delta=difference.mean(),
        feedback_std=feedback.std(),
        feedback_rmse=np.sqrt((feedback**2).mean()),
    )


def table():
    cadence = json.loads((ROOT / "cadence.json").read_text())
    records = {v["case"]: v for v in cadence["windows"]}
    raw = real.checked(real.MEASURED, real.SHA)
    order = [list(raw["joint_names"]).index(name) for name in real.AXES]
    old = ROOT.parents[2] / "task_p30w_core_v01/real/v01"
    meta = json.loads((old / "metrics.json").read_text())
    manifest = json.loads((FINAL / "run.json").read_text())
    for which, pair in [("first", "D04-D05"), ("second", "D06-D07")]:
        d = real.checked(old / (which + ".npz"), meta["pairs"][which]["trace_sha256"])
        s = real.checked(FINAL / (pair + ".npz"), manifest["files"][pair + ".npz"])
        ensure(
            d["axis_names"].tolist() == real.AXES == s["axes"].tolist(), "axis order"
        )
        ticks = d["board_ns"]
        np.testing.assert_array_equal(s["t_ns"], ticks - ticks[0])
        np.testing.assert_array_equal(s["command"], d["u"])
        for label, (lo, hi) in zip(pair.split("-"), d["edges_ns"], strict=True):
            lo += 10**9
            hi -= 10**9
            k = (ticks >= lo) & (ticks < hi)
            native = {}
            for name in ("target", "state"):
                t = raw[name + "_board_ns"]
                _, values = window(t, raw[name], name, lo, hi)
                native[name] = grid(values[:, order]).mean(axis=0)
                idx = real.prior(t, ticks[k])
                np.testing.assert_array_equal(raw[name][idx][:, order], d[name][k])
            rt = grid(d["target"][k])
            at = grid(s["mit"][k])
            r = grid(d["state"][k])
            a = np.column_stack([s["q"][k, :12], s["dq"][k, 12:]])
            for i, axis in enumerate(real.AXES):
                item = split(rt[:, i], at[:, i], r[:, i], a[:, i])
                check = records[label]["aligned50"]["analytic"]["per_axis"][i]
                ensure(abs(check - item["feedback_rmse"]) < 1e-12, "C16 mismatch")
                yield dict(
                    case=label,
                    joint=axis,
                    unit="rad" if i < 12 else "rad/s",
                    ticks=len(r),
                    native_target=native["target"][i],
                    native_feedback=native["state"][i],
                    **item,
                )


def check(save):
    rows = list(table())
    ensure(
        len(rows) == 64 and len({(r["case"], r["joint"]) for r in rows}) == 64,
        "four complete windows",
    )
    if save:
        with PATH.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if PATH.exists() or sys.argv[1:] == ["--verify"]:
        with PATH.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            ensure(
                reader.fieldnames == list(rows[0])
                and list(reader) == [{k: str(v) for k, v in r.items()} for r in rows],
                "tracking table",
            )
    return rows


if __name__ == "__main__":
    rows = check(sys.argv[1:] == ["--save-local"])
    print("Command vs feedback, verified", len(rows), "axis windows")
