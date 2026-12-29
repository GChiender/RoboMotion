"""D02 and continuous D04–D07 release windows. No resampling or phase adjustment."""

import csv
from io import StringIO
from pathlib import Path
import sys
import numpy as np

import assess
from core_v01 import real
from signals import NAMES, grid, HERE, need
from validation import read, table, write, utc, digest
import four
from view_data import packed

PAGE = HERE / "连续对照.html"
DEST = HERE / "transitions"
TEMPLATE = HERE / "continuous.html.in"


def rounded(z):
    return np.round(z, 6).tolist()


def pack_window(charts, rows, label, model_data, lo, off, end, raw, shaped):
    need(lo < off < end, "boundaries")
    full = slice(lo, end)
    measured = model_data["real"]
    entry = dict(
        n=int(end - lo),
        off=int(off - lo),
        raw=rounded(raw[full]),
        shaped=rounded(shaped[full]),
    )
    for key, (q, mit, gyro, angle) in model_data.items():
        entry[key] = dict(
            q=rounded(q[full].T),
            mit=rounded(mit[full].T),
            gyro=rounded(gyro[full]),
            yaw=rounded(angle[full]),
        )
        if key == "real":
            continue
        err = angle - measured[3]
        last = err[end] if end < len(err) else np.median(err[-25:])
        entry[key]["after"] = float(last - err[off])
        for stage, sel in [("request", slice(lo, off)), ("release", slice(off, end))]:
            center = sel.start
            e = q[sel] - measured[0][sel]
            target = mit[sel] - measured[1][sel]
            for i, name in enumerate(NAMES):
                rows.append(
                    dict(
                        window=label,
                        model=key,
                        stage=stage,
                        axis=name,
                        unit="rad" if i < 12 else "rad/s",
                        n=sel.stop - sel.start,
                        t0=(center - lo) * 0.02,
                        duration=(sel.stop - center) * 0.02,
                        rmse=float(np.sqrt(np.mean(e[:, i] ** 2))),
                        abs_peak=float(abs(e[:, i]).max()),
                        peak_at_s=float((center - lo + abs(e[:, i]).argmax()) * 0.02),
                        real_mean=float(measured[0][sel, i].mean()),
                        sim_mean=float(q[sel, i].mean()),
                        request_rmse=float(np.sqrt(np.mean(target[:, i] ** 2))),
                        request_limit_frames=int((abs(mit[sel, i]) >= 15).sum())
                        if i >= 12
                        else None,
                    )
                )
    charts[label] = entry


def build():
    charts, rows = {}, []
    folder = HERE / "short"
    assess.evidence(folder, read(folder / "index.json")["files"])
    with np.load(folder / "D02.npz") as z:
        m = dict(
            real=(
                z["measured"],
                grid(z["mit_raw"]),
                z["imu_raw"][:, 5],
                z["measured_deg"],
            )
        )
        for k in ("v02", "v031", "v035", "v036"):
            m[k] = (
                z[k + "_feedback"],
                grid(z[k + "_mit"]),
                z[k + "_gyro"][:, 2],
                z[k + "_deg"],
            )
        lo = int(np.searchsorted(z["t"], 0))
        off = lo + int(np.flatnonzero(z["cmd_raw"][lo:, 2] == 0)[0])
        pack_window(
            charts,
            rows,
            "D02",
            m,
            lo,
            off,
            len(z["t"]),
            z["cmd_raw"][:, 2],
            z["cmd"][:, 2],
        )
    d = four.data()
    y = real.yaw(d["imu"][:, 6:10])
    m = dict(
        real=(grid(d["state"]), grid(d["target"]), d["imu"][:, 5], np.degrees(y - y[0]))
    )
    for k in four.MODELS:
        v = four.load_log(k)
        m[k] = (
            np.c_[v["q"][:, :12], v["dq"][:, 12:]],
            grid(v["mit"]),
            v["velocity"][:, 5],
            np.degrees(v["yaw"] - v["yaw"][0]),
        )
    edges = np.searchsorted(d["board_ns"], d["edges_ns"])
    for i, (lo, off) in enumerate(edges):
        end = edges[i + 1, 0] if i < 3 else len(y)
        pack_window(
            charts,
            rows,
            assess.LABELS[i],
            m,
            int(lo),
            int(off),
            int(end),
            d["request"][:, 2],
            d["u"][:, 2],
        )
    return charts, rows


def page():
    content = TEMPLATE.read_text()
    need(content.count("__MOTION_DATA__") == 1, "template")
    return content.replace("__MOTION_DATA__", packed(build()[0]))


def verify(store=False):
    _, rows = build()
    paths = [
        Path(__file__).resolve(),
        HERE / "test_transition_data.py",
        TEMPLATE,
        HERE / "short/index.json",
        HERE / "history/index.json",
    ]
    if store:
        DEST.mkdir(exist_ok=False)
        table(DEST / "五段起转与松杆逐轴.csv", rows)
        with PAGE.open("x", encoding="utf-8") as f:
            f.write(page())
        write(
            DEST / "index.json",
            dict(
                utc=utc(),
                files={
                    str(p.relative_to(HERE)): digest(p)
                    for p in [*paths, PAGE, DEST / "五段起转与松杆逐轴.csv"]
                },
            ),
        )
    assess.evidence(HERE, read(DEST / "index.json")["files"])
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    need(
        (DEST / "五段起转与松杆逐轴.csv").read_bytes()
        == buf.getvalue().encode("utf-8-sig"),
        "csv",
    )
    need(PAGE.read_text() == page(), "transition output")
    print(len(rows), "per-axis stage comparisons verified")


if __name__ == "__main__":
    verify(sys.argv[1:] == ["--save"])
