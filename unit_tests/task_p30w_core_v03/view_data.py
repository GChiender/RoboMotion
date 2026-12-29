"""Build the self-contained, read-only local chart. No robot, server or network."""

import json
import csv
from pathlib import Path
import numpy as np

from signals import HERE, PAIRS, NAMES, need, recording, windows, real
from validation import read
import assess

VIEW = HERE / "对照.html"
REPORT = HERE / "release"


def packed(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")


def loadrows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build():
    p = HERE / "g04/comparison"
    phase = HERE / "phase"
    for folder, source in [
        (p, read(p / "hashes.json")),
        (phase, read(phase / "index.json")["files"]),
        (REPORT, read(REPORT / "index.json")["files"]),
    ]:
        assess.evidence(folder, source)
    metrics = read(REPORT / "report.json")
    g = read(p / "scores.json")
    stats = g["results"]["arc8"]["summary"]
    ppo = dict(
        gate=g["gate"],
        means={k: s["mean"]["wz_rmse_rad_s"] for k, s in stats.items()},
        kl=g["stop"]["sample_kl"],
        updates=g["stop"]["updates"],
        samples=g["stop"]["explore"],
    )
    out = dict(session=real.SESSION, sha=real.SHA, windows={}, ppo=ppo, names=NAMES)
    axis = loadrows(REPORT / "逐轴对照.csv")
    phase_rows = loadrows(phase / "16轴指令与反馈相位.csv")
    with (
        np.load(REPORT / "traces.npz", allow_pickle=False) as data,
        np.load(REPORT / "yaw.npz", allow_pickle=False) as yaw,
    ):
        for key, labels in PAIRS.items():
            d = recording(key)
            for label, (times, mask) in zip(labels.split("-"), windows(d), strict=True):
                np.testing.assert_array_equal(times, data[label + "_t"])
                raw = next(m for m in metrics["native"] if m["label"] == label)
                item = dict(
                    t=times.round(6).tolist(),
                    series={},
                    n=len(times),
                    states=raw["states"],
                    imu=raw["imu"],
                    targets=raw["targets"],
                    pair=labels,
                )
                for k in ("real", *assess.VERSIONS):
                    gy = yaw[key + "_" + ("gyro" if k == "real" else k + "_gyro")][mask]
                    u = data[label + ("_mit" if k == "real" else "_" + k + "_mit")]
                    q = data[label + "_" + k]
                    rec = dict(
                        q=q.T.round(6).tolist(),
                        u=u.T.round(6).tolist(),
                        gyro=gy.round(6).tolist(),
                    )
                    need(
                        gy.shape == (len(times),)
                        and u.shape == q.shape == (len(times), 16),
                        "shape",
                    )
                    if k != "real":
                        rec["metrics"] = next(
                            r
                            for r in metrics["windows"]
                            if r["window"] == label and r["version"] == k
                        )
                        rec["native"] = next(
                            r
                            for r in metrics["native"]
                            if r["label"] == label and r["version"] == k
                        )
                        selected = [
                            r
                            for r in axis
                            if r["window"] == label and r["version"] == k
                        ]
                        need([r["axis"] for r in selected] == list(NAMES), "axis order")
                        rec["axes"] = [
                            {
                                key: float(r[key])
                                for key in (
                                    "feedback_rmse",
                                    "cmd_rmse",
                                    "measured_cmd_mean",
                                    "sim_cmd_mean",
                                )
                            }
                            for r in selected
                        ]
                        rows = [
                            r
                            for r in phase_rows
                            if r["window"] == label
                            and r["version"] == k
                            and r["period"] == "all"
                        ]
                        if k != "v03":
                            need(
                                [r["axis"] for r in rows] == list(NAMES), "phase order"
                            )
                        rec["phase"] = [
                            {
                                key: float(r[key]) if r[key] else None
                                for key in (
                                    "command",
                                    "feedback",
                                    "residual",
                                    "equiv_command",
                                    "real_r2",
                                    "sim_r2",
                                )
                            }
                            for r in rows
                        ] or None
                    item["series"][k] = rec
                out["windows"][label] = item
    return out


def render():
    template = (Path(__file__).parent / "viewer.html.in").read_text()
    need(template.count("%%P30W%%") == 1, "template")
    return template.replace("%%P30W%%", packed(build()))


if __name__ == "__main__":
    html = render()
    if VIEW.exists():
        need(
            VIEW.read_text() == html,
            "viewer differs, keep original and use new revision",
        )
    else:
        with VIEW.open("x") as f:
            f.write(html)
    print(VIEW, len(html))
