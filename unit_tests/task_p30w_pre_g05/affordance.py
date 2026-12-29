"""Deterministic coordinate perturbations. No policy sampling or training."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from copy import deepcopy
import sys

import numpy as np
import timeline as tl
from core_v02.residual import Residual, LIMIT, SLEW
from core_v03.idle import Controller
from core_v01.world import World
from core_v01 import real
from restart_map import yaw

SCALE = 0.2


class Probe(Residual, Controller):
    """Project one deterministic input through the original residual contract."""


def falling(prev, now):
    return (
        not any(prev[:2])
        and not any(now[:2])
        and prev[2] * now[2] > 0
        and abs(prev[2]) > abs(now[2])
    )


def sample(c, w0, first, j, amp):
    w = deepcopy(w0)
    act = np.zeros(16)
    act[j] = amp
    s0 = w.saturation.copy()
    y = []
    opportunities = 0
    limits = 0
    top = 0.0
    for i in range(first, c.off + tl.H):
        y.append(yaw(w.data))
        now = c.d["u"][i]
        if falling(c.d["u"][i - 1], now):
            opportunities += 1
            w.controller.request(act)
        out = w.step(now)
        limits += int((abs(out[12:, 1]) >= 15).sum())
        delta = w.controller.delta
        if not now.any():
            tl.need(not delta.any(), "residual after zero")
        top = max(top, abs(delta[j]))
        if amp == 0:
            np.testing.assert_array_equal(c.sim["mit"][i], out)
            np.testing.assert_array_equal(c.sim["q"][i + 1], w.data.qpos[w.qi])
    y = np.degrees(np.unwrap(y + [yaw(w.data)]))
    y -= y[0]
    actual = c.y
    last = c.off + tl.H
    off = c.off - first
    e = y - (actual[first : last + 1] - actual[first])
    return dict(
        event=c.tag,
        axis=tl.NAMES[j] if amp else "zero",
        amount=amp,
        start_ms=-20 * off,
        active_ticks=opportunities,
        peak_projected=top,
        peak_unit="rad" if j < 12 else "rad/s",
        before_off=y[off],
        after_off=y[-1] - y[off],
        error_after_deg=e[-1] - e[off],
        combined_deg=y[-1],
        error_total_deg=e[-1],
        clips=(w.saturation - s0).sum(),
        wheel_limits=limits,
    )


def probes(group):
    d = group[0].d
    w = World()
    w.controller = Probe(w.joint_range, enabled=True)
    w.reset(**real.observed_initial(d))
    output = []
    queue = list(group)
    for i, v in enumerate(d["u"]):
        if (
            queue
            and i >= queue[0].on
            and (i == queue[0].off or falling(d["u"][i - 1], v))
        ):
            c = queue.pop(0)
            output.append(sample(c, w, i, 0, 0.0))
            for j in range(16):
                for amp in [-SCALE, SCALE]:
                    output.append(sample(c, w, i, j, amp))
        u = w.step(v)
        np.testing.assert_array_equal(u, group[0].sim["mit"][i])
    tl.need(not queue, "missing probe")
    return output


def summarize(records):
    rows = []
    for i in range(0, len(records), 33):
        ref = records[i]
        for j in range(16):
            a, b = records[i + 2 * j + 1 : i + 2 * j + 3]
            tl.need(
                a["event"] == b["event"] == ref["event"]
                and a["axis"] == b["axis"] == tl.NAMES[j]
                and a["amount"] == -SCALE
                and b["amount"] == SCALE,
                "probe order",
            )
            tl.need(
                len({a["active_ticks"], b["active_ticks"], ref["active_ticks"]}) == 1,
                "different input",
            )
            change = (b["combined_deg"] - a["combined_deg"]) / 2
            com = (b["combined_deg"] + a["combined_deg"]) / 2 - ref["combined_deg"]
            rows.append(
                dict(
                    event=ref["event"],
                    axis=a["axis"],
                    ticks=ref["active_ticks"],
                    minus_effect_deg=a["combined_deg"] - ref["combined_deg"],
                    plus_effect_deg=b["combined_deg"] - ref["combined_deg"],
                    half_diff_deg=change,
                    midpoint_shift_deg=com,
                    post_half_diff_deg=(b["after_off"] - a["after_off"]) / 2,
                    zero_error_deg=ref["error_total_deg"],
                    clips=a["clips"] + b["clips"],
                    wheel_limits=a["wheel_limits"] + b["wheel_limits"],
                )
            )
    return rows


def run(path):
    tl.need(np.all(LIMIT * np.tanh(SCALE) < SLEW), "unexpected step limit")
    raw, cs = tl.load()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [z for results in pool.map(probes, [cs[:1], cs[1:]]) for z in results]
    table = summarize(rows)
    tl.table(path / "局部干预.csv", rows)
    tl.table(path / "干预半差.csv", table)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
