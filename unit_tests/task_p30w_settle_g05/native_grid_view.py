"""Offline matrix of paired raw MIT replays at fixed hardware clocks. No absolute timestamps."""

from argparse import ArgumentParser
from itertools import product
import json
import math
import numpy as np
from review import BASE, ROOT, check, close, rows
from delay_check import CONDITIONS

DIR = BASE / "solver_native_report"
PAGE = ROOT / "实录与步长复核.html"
FORM = ROOT / "native_grid.template.html"
cases = ("D02", "D04", "D05", "D06", "D07")
surface = ("0.5", "0.7", "0.9")
factors = (1, 2, 4, 8)
windows = ((0, 20), (20, 100), (100, 200), (200, 600), (0, 600))
axis_names = tuple(
    f"{side}_{joint}_joint"
    for joint in ("hip", "thigh", "calf", "foot")
    for side in ("FL", "FR", "RL", "RR")
)
info = "actual_deg sim_deg yaw_delta_deg measured_first_ms measured_last_ms imu_n state_n".split()
metrics = "leg_rmse wheel_rmse gyro_x gyro_y gyro_z clips pre_clips".split()
fields = (*info, *metrics, *axis_names)
key_columns = "event mu queue preroll_ms factor".split()
match = key_columns + " source origin start_ms end_ms step_ms".split()


def cell(r, joints):
    keys = tuple(r[k] for k in key_columns)
    ev, mu, q, ms, f = keys
    expected = "exported" if ev in cases[:3] else "incomplete"
    start, end = int(r["start_ms"]), int(r["end_ms"])
    index = windows.index((start, end))
    check(
        ev in cases
        and mu in surface
        and q in CONDITIONS
        and ms in ("0", "200")
        and int(f) in factors
        and float(r["step_ms"]) == 0.5 / int(f)
        and r["source"] == expected
        and r["origin"] == "board"
        and start < float(r["measured_first_ms"]) < float(r["measured_last_ms"]) <= end
        and int(r["imu_n"]) >= 2
        and int(r["state_n"]) >= 2,
        "wrong measurement window",
    )
    check(
        len(joints) == 16
        and all(
            a["axis"] == name
            and all(a[k] == r[k] for k in match)
            and a["unit"] == ("rad/s" if i >= 12 else "rad")
            for i, (a, name) in enumerate(zip(joints, axis_names, strict=True))
        ),
        "joint identity",
    )
    axes = [float(a["rmse"]) for a in joints]
    data = [float(r[k]) for k in (*info, *metrics)] + axes
    check(
        all(map(math.isfinite, data)) and min(data[len(info) :]) >= 0, "invalid metrics"
    )
    close(
        [
            data[1] - data[0],
            np.sqrt(np.mean(np.square(axes[:12]))),
            np.sqrt(np.mean(np.square(axes[12:]))),
        ],
        [data[2], float(r["leg_rmse"]), float(r["wheel_rmse"])],
        "inconsistent units",
    )
    return "/".join((*keys, str(index))), data


def pack(events, joints):
    check(len(events) == 4800 and len(joints) == 76800, "partial native grid")
    table = {}
    physical = {}
    for i, r in enumerate(events):
        k, data = cell(r, joints[16 * i : 16 * i + 16])
        ref = (r["event"], r["start_ms"], r["end_ms"])
        raw = data[:1] + data[3:7]
        check(
            physical.setdefault(ref, raw) == raw and k not in table,
            "different reference or duplicate",
        )
        table[k] = data
    keys = {
        "/".join(map(str, j))
        for j in product(cases, surface, CONDITIONS, (0, 200), factors, range(5))
    }
    check(set(table) == keys and len(physical) == 25, "unpaired actions")
    return dict(
        cases=cases,
        surface=surface,
        queues=CONDITIONS,
        windows=windows,
        factors=factors,
        fields=fields,
        table=table,
    )


def build():
    payload = pack(rows(DIR / "windows.csv"), rows(DIR / "axes.csv"))
    tpl = FORM.read_text()
    check(tpl.count("__DATA__") == 1, "display binding")
    block = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    check("<" not in block and ">" not in block, "invalid display value")
    return tpl.replace("__DATA__", block)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--write", action="store_true")
    options.add_argument("--check", action="store_true")
    args = p.parse_args()
    page = build()
    if args.write:
        with PAGE.open("x") as stream:
            stream.write(page)
    check(PAGE.read_text() == page, "rebuild mismatch")
    print(PAGE.name, len(page), "verified")
