"""Create a local comparison page with no network or device dependencies."""

from pathlib import Path
import base64
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "result"


def read(path):
    with (DATA / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compact(t):
    return np.round(np.asarray(t, dtype=float), 6).tolist()


def body():
    data = read("松杆逐拍.csv")
    contact = read("contact/轮地分解.csv")
    axes = [k[5:] for k in data[0] if k.startswith("real_") and k.endswith("_joint")]
    if len(axes) != 16:
        raise ValueError("axis list")
    examples = {}
    for t in read("时间线.csv"):
        code = t["event"]
        rows = [x for x in data if x["event"] == code]
        pack = {
            k: compact([x[k] for x in rows])
            for k in rows[0]
            if k not in ("event", "board_ns")
        }
        pack.update(
            incomplete=t["status"] == "incomplete",
            kd=int(t["kd_grid_from_grid_ms"]),
            sign=int(t["sign"]),
            raw=float(t["kd5_ms"]),
            origin=float(t["grid_ms"]),
            contact=[],
        )
        for n in (0, 200, 400):
            blob = []
            for x in contact:
                if (
                    x["id"] != f"{code}_same_base_0_7_100"
                    or int(x["begin_ms"]) != n
                    or x["wheel"] == "all"
                ):
                    continue
                norm = float(x["jz"])
                blob.append(
                    [
                        x["wheel"],
                        norm / 0.2,
                        float(x["support_s"]) / 0.2,
                        float(x["v_roll_m_s"]) if norm else None,
                        float(x["v_side_m_s"]) if norm else None,
                        float(x["near_limit_share"]) if norm else None,
                        float(x["angular_z"]),
                    ]
                )
            if len(blob) != 4:
                raise ValueError("wheel order")
            pack["contact"].append(blob)
        examples[code] = pack
    restart = {}
    with np.load(DATA / "restart.npz", allow_pickle=False) as d:
        if list(d["order"]) != ["keep74", "forget74", "keep75", "forget75", "freeze75"]:
            raise ValueError("branch order")
        for (w, sign, n), angles in zip(d["trials"], d["deg"], strict=True):
            k = ("L" if w > 0 else "R") + ("S" if sign > 0 else "X") + str(int(n))
            restart[k] = compact(angles)
    return dict(axes=axes, events=examples, restart=restart)


def page():
    template = (HERE / "browser.html.in").read_text()
    for key, file in [
        ("high", "高摩擦反例"),
        ("middle", "中速解析预检"),
        ("boundary", "速度表示边界"),
    ]:
        encoded = base64.b64encode(
            (HERE / "figures" / (file + ".png")).read_bytes()
        ).decode("ascii")
        template = template.replace("@" + key + "@", "data:image/png;base64," + encoded)
    return template.replace(
        "@payload@",
        json.dumps(
            body(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    dest = HERE / "复核.html"
    if sys.argv[1:] == ["--check"]:
        if dest.read_text() != page():
            raise ValueError("stale page")
    elif not sys.argv[1:]:
        dest.write_text(page())
    else:
        raise ValueError("no such option")
