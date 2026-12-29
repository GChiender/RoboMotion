"""Build a local-only HTML comparison of verified MIT replays, without any absolute clocks."""

from pathlib import Path
import sys
import base64
import json
import numpy as np
import brake_native as b
from review import ROOT, BASE, check, close, rows


def encode(values):
    v = np.asarray(values, dtype=float)
    check(v.ndim == 2 and v.size > 0 and np.isfinite(v).all(), "bad display series")
    # The zero of each channel remains exact. Display only, independent of scoring.
    step = np.max(abs(v), axis=1) / 32767
    data = np.rint(v / np.where(step, step, 1.0)[:, None]).astype("<i2")
    block = [len(v[0]), step.tolist(), base64.b64encode(data.tobytes()).decode("ascii")]
    check(
        np.all(abs(decode(block) - v) <= step[:, None] * 0.500001 + 1.0e-14),
        "lossy display bound",
    )
    return block


def decode(block):
    n, d, s = block
    check(
        type(d) is list and len(d) > 0 and type(n) is int and n > 0,
        "corrupt display header",
    )
    return (
        np.frombuffer(base64.b64decode(s, validate=True), "<i2").reshape(len(d), n)
        * np.array(d)[:, None]
    )


def pick_key(k, initial):
    return "|".join(map(str, (*k, initial)))


def make_page(template, info):
    check(template.count("__RECORDS__") == 1, "chart placeholder")
    raw = json.dumps(info, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return template.replace(
        "__RECORDS__",
        raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"),
    )


def build():
    raw, cases = b.checked_data()
    results = rows(BASE / "mit_stats/mit_trials.csv")
    index = {}
    for r in results:
        k = (
            r["event"],
            float(r["mu"]),
            r["queue"].removeprefix("rolling_"),
            int(r["preroll_ms"]),
            r["origin"],
        )
        index[pick_key(k, r["initial"])] = r
    check(len(results) == len(index) == 960, "expected 960 results")
    reference = {}
    source = {}
    for tag, c in cases.items():
        for label, t in [("board", c.edge), ("grid", c.t)]:
            times = []
            arrays = []
            for name in ("imu", "state"):
                clock = raw[name + "_board_ns"]
                mask = (clock > t) & (clock <= t + 600 * b.MS)
                times.append(clock[mask] - t)
                arrays.append(raw[name][mask])
            a, q = arrays
            yaw = np.degrees(b.tl.real.yaw(a[:, 6:10]))
            angles = np.c_[yaw - yaw[0], a[:, 3:6]]
            joints = np.c_[q[:, :12, 0], q[:, 12:, 1]]
            check(
                angles.shape == (120, 4) and joints.shape == (300, 16),
                "sampling changed",
            )
            source[(tag, label)] = (times, angles, joints)
            reference[tag + "|" + label] = dict(
                t=[(clock / b.MS).tolist() for clock in times],
                imu=encode(angles.T),
                joint=encode(joints.T),
                offset=float(t - c.edge) / b.MS,
                status=c.status,
                actual=float(angles[-1, 0]),
            )
    trials = {}
    for k in b.jobs():
        ts0, angles, joints = source[k[0], k[4]]
        for name, folder in [("zero", "mit_native"), ("rolling", "mit_velocity")]:
            key = pick_key(k, name)
            r = index[key]
            with np.load(BASE / folder / b.filename(k), allow_pickle=False) as data:
                pose = data["pose"]
                y = b.rep.short.lookup(data["yaw"][:, None], ts0[0])
                sim_i = np.column_stack(
                    [y - y[0], b.rep.short.lookup(pose, ts0[0])[:, 32:35]]
                )
                sim_q = b.velocity_and_position(b.rep.short.lookup(pose, ts0[1]))
            err = np.sqrt(np.mean((sim_q - joints) ** 2, axis=0))
            ang = np.sqrt(np.mean((sim_i[:, 1:] - angles[:, 1:]) ** 2, axis=0))
            close(err, [float(r[n]) for n in b.tl.NAMES], "axis comparison")
            close(ang, [float(r["gyro_" + a]) for a in "xyz"], "gyro comparison")
            close(
                [sim_i[-1, 0] - angles[-1, 0], angles[-1, 0]],
                [float(r["yaw_delta_deg"]), float(r["actual_deg"])],
                "angle",
            )
            trials[key] = dict(
                imu=encode(sim_i.T),
                joint=encode(sim_q.T),
                rmse=err.tolist(),
                gyro=ang.tolist(),
                sim=float(r["sim_deg"]),
                error=float(r["yaw_delta_deg"]),
            )
    return dict(source=reference, trials=trials)


def render(target):
    stub = (ROOT / "brake_view.template.html").read_text()
    page = make_page(stub, build())
    with target.open("x", encoding="utf-8") as f:
        f.write(page)
    print(target, target.stat().st_size)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        blob = (ROOT / "制动实录对照.html").read_text()
        check(
            make_page((ROOT / "brake_view.template.html").read_text(), build()) == blob,
            "changed offline visualization",
        )
        print("Verified 960 records and 10 measurement intervals")
    else:
        render(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "制动实录对照.html"))
