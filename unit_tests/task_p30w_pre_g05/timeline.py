"""Board-time diagnostics. All board lookups are zero-order holds to the past."""

import csv
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

import clock_audit as ca
import four
from core_v01 import real
from core_v01.__main__ import simulate
from core_v03.idle import Controller, QUIET_TICKS
from signals import HERE as OLD, NAMES, digest, need, check

ROOT = Path(__file__).resolve().parent
MS = 1_000_000
DT = 20 * MS
H = 30
RAW2 = "b7090cd62166d8b4a99685a9cfdc169d3c5eaa0a125353bb53b359ac12f79786"
RAW4 = "965d6167b795db4bf96940c9076ee8d1749e66e87c66f7d79beeb5dd132d6b50"
LABELS = ("D02", "D04", "D05", "D06", "D07")


def confirm(flags):
    count = 0
    for i, ok in enumerate(flags):
        count = count + 1 if ok else 0
        if count >= QUIET_TICKS:
            return i
    return None


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v).__name__)


def dump(path, info):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False, default=plain)
        f.write("\n")


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        dst = csv.DictWriter(f, fieldnames=list(rows[0]))
        dst.writeheader()
        dst.writerows(rows)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def first(mask):
    events = np.flatnonzero(mask)
    need(len(events) > 0, "missing expected edge")
    return int(events[0])


def still(rate, dq, down_z):
    return (
        (np.linalg.norm(rate, axis=-1) < 0.08)
        & (np.max(abs(dq), axis=-1) < 0.15)
        & (down_z < -0.98)
    )


def down(q):
    u = q / np.linalg.norm(q, axis=1, keepdims=True)
    return 2 * np.sum(u[:, :2] ** 2, axis=1) - 1


def changed_at(times, values, edge):
    # Find nearest transition into zero on the same release, never a later pulse.
    k = np.flatnonzero((values[:-1] != 0) & (values[1:] == 0)) + 1
    near = k[abs(times[k] - edge) <= 100 * MS]
    need(len(near) == 1, "ambiguous zero")
    i = int(near[0])
    return times[i - 1], times[i]


def board(raw, grid, edges):
    d = ca.measured(raw, grid)
    ci = real.prior(raw["cmd_board_ns"], grid)
    d.update(
        board_ns=grid,
        request=raw["cmd"][ci],
        requested_ns=raw["cmd_board_ns"][ci],
        axis_names=np.asarray(NAMES),
        u=ca.drive(raw, grid, 0),
        edges_ns=np.array(edges),
    )
    for k in ("target", "state", "imu"):
        t = raw[k + "_board_ns"]
        d[k + "_ns"] = t[real.prior(t, grid)]
    check(d)
    return d


@dataclass(frozen=True)
class Case:
    tag: str
    status: str
    d: dict
    sim: dict
    edge: int
    on: int
    off: int
    end: int

    @property
    def t(self):
        return self.d["board_ns"][self.off]

    @property
    def sign(self):
        return int(np.sign(self.d["request"][self.on, 2]))

    @property
    def y(self):
        return np.degrees(real.yaw(self.d["imu"][:, 6:10]))

    @property
    def z(self):
        return np.degrees(self.sim["yaw"])


def load():
    raw = ca.raw()
    meta = ca.read(ca.METADATA)
    a, b = meta[1]["command_intervals"][0]["board_ns"]
    t = np.arange(a - 200 * MS, b + 1500 * MS, DT, dtype=np.int64)
    short = board(raw, t, [(a, b)])
    v2 = simulate(
        [("D02", "walk", u) for u in short["u"]],
        real.observed_initial(short),
        controller=Controller(),
    )
    file = OLD / "short/D02.npz"
    need(digest(file) == RAW2, "D02 digest")
    with np.load(file, allow_pickle=False) as z:
        for k, prev in [
            ("u", "cmd"),
            ("request", "cmd_raw"),
            ("state", "state_raw"),
            ("target", "mit_raw"),
            ("imu", "imu_raw"),
            ("board_ns", "board_ns"),
        ]:
            np.testing.assert_array_equal(short[k], z[prev])
        for k in ("base", "mit", "accepted"):
            np.testing.assert_array_equal(v2[k], z["v035_" + k])
    d = four.data()
    long = board(raw, d["board_ns"], raw["turn_command_board_ns"])
    for k in d:
        np.testing.assert_array_equal(d[k], long[k])
    v = four.load_log("v037")
    cases = []
    for label in LABELS:
        idx = int(label[-1])
        data, sim, j = (short, v2, 0) if idx == 2 else (d, v, idx - 4)
        m = meta[idx - 1]
        on, off = m["command_intervals"][0]["board_ns"]
        np.testing.assert_array_equal([on, off], data["edges_ns"][j])
        ticks = data["board_ns"]
        start, stop = ticks.searchsorted([on, off])
        end = (
            len(ticks)
            if j + 1 == len(data["edges_ns"])
            else ticks.searchsorted(data["edges_ns"][j + 1, 0])
        )
        need(
            stop + H < end
            and data["request"][start:stop, 2].all()
            and not data["request"][stop:end].any(),
            "release horizon",
        )
        cases.append(
            Case(
                label,
                m["strict_export"],
                data,
                sim,
                off,
                int(start),
                int(stop),
                int(end),
            )
        )
    need(
        list(raw["target_fields"])[:6]
        == ["position", "velocity", "effort", "stiffness", "damping", "max_effort"],
        "MIT order",
    )
    order = [list(raw["joint_names"]).index(x) for x in NAMES]
    for name in ["state", "target"]:
        raw[name] = raw[name][:, order]
    raw["joint_names"] = np.asarray(NAMES)
    return raw, cases


def timing(raw, c):
    t, o, end, d, v = c.t, c.off, c.end, c.d, c.sim
    pad_prev, pad_zero = changed_at(
        raw["gamepad_board_ns"], raw["gamepad"][:, 2], c.edge
    )
    cmd_prev, cmd_zero = changed_at(raw["cmd_board_ns"], raw["cmd"][:, 2], c.edge)
    need(cmd_zero == c.edge, "wrong return")
    kdt = raw["target_board_ns"]
    k0 = int(kdt.searchsorted(c.edge))
    kd = raw["target"][:, 12:, 4]
    ki = k0 + first((kd[k0:] == 5).all(axis=1))
    need(np.all(kd[k0 - 1 : ki] == 3), "unexpected pre-KD")
    kt = kdt[ki]
    it = raw["imu_board_ns"]
    i0, i1 = real.prior(it, np.array([c.edge, c.edge + H * DT]))
    attitude = real.attitude_check(raw["imu"][i0 : i1 + 1], it[i0 : i1 + 1])
    sy = real.yaw(raw["imu"][i0 : i1 + 1, 6:10])
    # Continuous archive checks are independent of any physics replay.
    t0, t1 = t - 200 * MS, t + H * DT
    quality = {}
    for tag in ("state", "target", "imu", "cmd", "gamepad"):
        ts = raw[tag + "_board_ns"]
        a = ts.searchsorted(t0) - 1
        b = ts.searchsorted(t1) + 1
        need(a >= 0 and b <= len(ts), tag + " coverage")
        dd = np.diff(ts[a:b])
        need(np.all(dd > 0), tag + " out of order")
        if tag != "gamepad":
            real.check_clock(ts[a:b], tag)
            real.check_values(raw[tag][a:b], tag)
        if tag == "state":
            need(np.all(raw[tag][a:b, :, -1] == 0), "state heart convention")
            quality["state_heart"] = "constant_zero"
        if tag == "target":
            heart = raw[tag][a:b, :, -1]
            quality[tag + "_heart_errors"] = int(
                np.sum(np.diff(heart, axis=0) % 200 != 1)
            )
        quality[tag + "_max_gap_ms"] = dd.max() / MS
        quality[tag + "_n"] = b - a
    sensors = slice(o, end)
    measured = still(
        d["imu"][sensors, 3:6], d["state"][sensors, :, 1], down(d["imu"][sensors, 6:10])
    )
    simulated = still(
        v["velocity"][sensors, 3:6],
        v["dq"][sensors],
        down(v["base"][sensors][:, [4, 5, 6, 3]]),
    )

    def stamp(ok):
        j = confirm(ok)
        return (
            j * 20
            if j is not None
            else ("short" if len(ok) < QUIET_TICKS else "not_seen")
        )

    k = int(d["board_ns"].searchsorted(kt)) - o
    h = first(~(d["u"][sensors] != 0).any(axis=1))
    ha = first(~(v["accepted"][sensors] != 0).any(axis=1))
    need(0 < k <= h <= H and h == ha, "check edge order")
    y, z = c.y, c.z

    def iy(i):
        return y[o + i] - y[o]

    def iz(i):
        return z[o + i] - z[o]

    def change(i):
        return iz(i) - iy(i)

    bias = z - y
    end_bias = bias[end] if end < len(bias) else np.median(bias[-25:])

    def norm(j):
        return float((j - c.edge) / MS)

    info = dict(
        event=c.tag,
        status=c.status,
        sign=c.sign,
        cmd_zero_ns=c.edge,
        gamepad_nonzero_ms=norm(pad_prev),
        gamepad_zero_ms=norm(pad_zero),
        cmd_nonzero_ms=norm(cmd_prev),
        grid_ms=norm(t),
        kd_previous_ms=norm(kdt[ki - 1]),
        kd5_ms=norm(kt),
        kd_grid_from_grid_ms=k * 20,
        shaped_zero_from_grid_ms=h * 20,
        shaped_zero_from_cmd_ms=norm(t + h * DT),
        measured_still_confirm_grid_ms=stamp(measured),
        sim_still_confirm_grid_ms=stamp(simulated),
        grid_gap_ms=(end - o) * 20,
        raw_imu_delta_deg=np.degrees(sy[-1] - sy[0]),
        imu_prior_start_ms=norm(it[i0]),
        imu_prior_end_ms=norm(it[i1]),
        gyro_minus_imu_deg=attitude["final_delta_deg"],
        actual_600_deg=iy(H),
        sim_600_deg=iz(H),
        err_to_kd_deg=change(k),
        err_kd_to_zero_deg=change(h) - change(k),
        err_zero_to_600_deg=change(H) - change(h),
        err_600_deg=change(H),
        along_600_deg=c.sign * change(H),
        tail_deg=end_bias - bias[o + H],
        err_original_end_deg=end_bias - bias[o],
        **quality,
    )
    rows = []
    for j in range(H + 1):
        i = o + j
        row = dict(
            event=c.tag,
            ms=j * 20,
            board_ns=d["board_ns"][i],
            request=d["request"][i, 2],
            shaped=d["u"][i, 2],
            accepted=v["accepted"][i, 2],
            real_kd=d["target"][i, 12, 4],
            sim_kd=v["mit"][i, 12, 4],
            real_z=d["imu"][i, 5],
            sim_z=v["velocity"][i, 5],
            actual_deg=iy(j),
            sim_deg=iz(j),
            error_deg=change(j),
        )
        for p, ax in enumerate(NAMES):
            field = int(p >= 12)
            for tag, arr in [
                ("real", d["state"][i, :, field]),
                ("actual_mit", d["target"][i, :, field]),
                ("sim", (v["dq"] if field else v["q"])[i]),
                ("sim_mit", v["mit"][i, :, field]),
            ]:
                row[tag + "_" + ax] = arr[p]
        rows.append(row)
    return info, rows


def run(folder):
    raw, cases = load()
    archive = OLD / "history/连续四段偏航分段.csv"
    need(digest(archive) == RAW4, "legacy digest")
    with archive.open(encoding="utf-8-sig") as f:
        previous = [
            float(x["stop_drift"]) for x in csv.DictReader(f) if x["version"] == "v037"
        ]
    summary, grid = [], []
    for c in cases:
        info, rows = timing(raw, c)
        summary.append(info)
        grid.extend(rows)
    np.testing.assert_allclose(
        [r["err_original_end_deg"] for r in summary[1:]], previous, rtol=0, atol=1e-10
    )
    table(folder / "时间线.csv", summary)
    table(folder / "松杆逐拍.csv", grid)
    dump(
        folder / "times.json",
        dict(
            raw_sha256=real.SHA,
            board=four.PINS["board"],
            baseline=four.PINS["v037"],
            short=RAW2,
            events=summary,
        ),
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
