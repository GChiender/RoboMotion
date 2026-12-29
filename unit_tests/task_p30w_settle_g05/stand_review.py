"""Score unrounded angles and validate all measured IMU sample ages, including the three-turn return."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
from review import (
    BASE,
    ROOT,
    check,
    close,
    select,
    load_trace,
    rows,
    key,
    compare,
    fingerprint,
    finite,
)
from from_stand import sweep, classify, score, CONDITIONS
from imu_quadrature import paired, from_body, extra
from measure import tl

KEY = "mu target pair part"
OLD = BASE / "stand"
NEW = BASE / "stand200"


def recorded(folder, r):
    name = "pair" if int(r["pair"]) else "single"
    target = r["target"] if int(r["part"]) == 1 else str(-int(r["target"]))
    return load_trace(folder / f"{name}_{r['mu']}_{target}_{r['part']}.npz")


def observations(d, n):
    x = from_body(d["body"][9 : n * 40 : 10])
    check(x.shape == (4 * n, 6), "IMU length")
    close(x[2::4], np.c_[d["gyro"], d["down"]][1 : n + 1], "gyro age")
    return x


def inspect_nominal(r, d):
    n = round(float(r["active_s"]) / 0.02)
    tail = 200 if int(r["pair"]) else 500
    observations(d, n)
    y = d["body"][39::40]
    q, x, t, z = y[:, 6:].T
    h = np.arctan2(2 * (q * z + x * t), 1.0 - 2 * (t * t + z * z))
    close(
        np.unwrap(h[:-1]) - np.unwrap(h[:-1])[0],
        np.unwrap(d["yaw"][1:]) - d["yaw"][1],
        "pose history",
    )
    close(np.angle(np.exp(1j * (h[:-1] - d["yaw"][1:]))), 0.0, "heading alignment")
    stats = score(d, float(r["target"]), n, tail)
    for name, v in stats.items():
        if isinstance(v, str):
            check(r[name] == v, "mismatch " + name)
        else:
            close(float(r[name]), v, "trace " + name)
    sparse, fine = paired(d, n)
    check(("packet" in d) == ("sparse_bias" in r), "mismatched sensor channel")
    if "packet" in d:
        close(float(r["sparse_bias"]), sparse - float(r["at_zero"]), "sparse reference")
    close(float(r["imu_deg"]), fine if "packet" in d else sparse, "integral")
    return sparse, fine


def counts(data):
    check(len(data) > 0, "empty stand matrix")
    seen = set()
    for r in data:
        k = key(r, KEY)
        check(k not in seen, "nonunique episode")
        seen.add(k)
        check(r["result"] == classify(r), "inconsistent pass")
        check(r["status"] == "released", "aborted angular test")
        check(
            int(r["pair"]) in (0, 1)
            and int(r["part"]) in (1, 2)
            and int(r["part"]) <= 1 + int(r["pair"]),
            "invalid segment",
        )
        v = finite(
            r,
            "mu target active_s at_zero final_deg error_deg short_deg imu_deg estimate_bias peak_wheel max_xy peak_wz peak_heading peak_ref peak_norm all_n net_deg",
        )
        close(
            float(r["target"]) + float(r["error_deg"]),
            float(r["final_deg"]),
            "unwrapped target",
        )
        close(
            float(r["at_zero"]) + float(r["estimate_bias"]),
            float(r["imu_deg"]),
            "IMU estimate",
        )
        check(0 < float(r["peak_ref"]) <= 0.8 + 1.0e-12, "reference")
        fingerprint(r["sha"])
    unique = [r for r in data if r["pair"] == "0" or r["part"] == "2"]
    group = [r for r in unique if r["pair"] == "0"]
    worst = lambda term: max(abs(float(r[term])) for r in unique)
    return dict(
        total=len(data),
        unique=len(unique),
        bad=sum(r["result"] != "ok" for r in unique),
        single=len(group),
        bad_single=sum(r["result"] != "ok" for r in group),
        peak_1500=worst("short_deg"),
        peak_4000=worst("error_deg"),
        mae=np.mean([abs(float(r["error_deg"])) for r in unique]),
        peak_imu=worst("estimate_bias"),
        peak_wz=worst("peak_wz"),
        peak_heading=worst("peak_heading"),
        peak_wheel=worst("peak_wheel"),
        peak_xy=worst("max_xy"),
        peak_rl=worst("rl_n"),
        peak_rl20=worst("rl_20n"),
        net=max(
            (abs(float(r["net_deg"])) for r in unique if r["part"] == "2"), default=None
        ),
        peak_late=max(abs(float(r["late_deg"])) for r in group),
        late_outside=sum(abs(float(r["late_deg"])) > 2.0 for r in group),
        late_moving=sum(r["quiet10000"] != "1" for r in group),
        peak_4_to_10=max(abs(float(r["slow_shift"])) for r in group),
    )


def read(folder, label):
    data = rows(folder / (label + ".csv"))
    expected = [(*s, 0, 1) for s in (extra() if label == "extra" else sweep())]
    if label == "nominal":
        expected.extend(
            (mu, t, 1, n) for mu, t in sweep() if abs(t) == 1080 for n in [1, 2]
        )
    index = select(data, KEY, expected)
    check(
        all(r["label"] == ("nominal" if label == "extra" else label) for r in data),
        "wrong queue",
    )
    for k, r in index.items():
        if r["pair"] == "1" and r["part"] == "1":
            same = index[k[0], k[1], "0", "1"]
            for f in (
                "sha",
                "active_s",
                "imu_deg",
                "final_deg",
                "error_deg",
                "short_deg",
                "peak_wz",
                "peak_heading",
                "max_xy",
                "rl_n",
            ):
                check(same[f] == r[f], ("unequal first turn", k, f))
        if r["part"] == "1":
            close(float(r["net_deg"]), float(r["final_deg"]), "first heading")
    return counts(data), index


def physical(folder, data):
    records = {}
    for k, r in data.items():
        d = recorded(folder, r)
        n = round(float(r["active_s"]) / 0.02)
        if r["part"] == "2":
            earlier = data[k[0], str(-int(k[1])), "1", "1"]
            p = recorded(folder, earlier)
            start = from_body(p["body"][-1:])[0]
            close(
                np.r_[d["gyro"][0], d["down"][0]],
                from_body(p["body"][-11:-10])[0],
                "reset IMU history",
            )
            joined = np.degrees(np.unwrap(np.r_[p["yaw"], d["yaw"]] - p["yaw"][0]))
            close(np.median(joined[-25:]), float(r["net_deg"]), "net heading")
            prior = len(p["body"])
        else:
            start = (
                recorded(NEW, r)["boundary"] if "boundary" not in d else d["boundary"]
            )
            prior = 0
        check(prior + len(d["body"]) == int(r["finish_tick"]), "wrong duration")
        if "boundary" in d:
            close(start, d["boundary"], "segment join")
        else:
            d["boundary"] = start
        sparse, fine = inspect_nominal(r, d)
        records[k] = dict(
            sparse=sparse - float(r["at_zero"]),
            fine=fine - float(r["at_zero"]),
            steps=len(d["body"]),
            frames=n * 4,
        )
    return records


def assess(labels=CONDITIONS, fresh=True):
    report = []
    pairs = []
    legacy = []
    counter = 0
    frames = 0
    for label in labels:
        a, old = read(OLD, label)
        b, new = read(NEW, label)
        for v, s in [(50, a), (200, b)]:
            report.append(dict(hz=v, queue=label, **s))
        if label == "nominal":
            for v, folder, d in [(50, OLD, old), (200, NEW, new)]:
                sources = physical(folder, d)
                for k, values in sources.items():
                    legacy.append(
                        dict(
                            source=v, **dict(zip(KEY.split(), k, strict=True)), **values
                        )
                    )
                    counter += values["steps"]
                    if v == 200:
                        frames += values["frames"]
        for k, r in old.items():
            s = new[k]
            entry = dict(
                label=label,
                **dict(zip(KEY.split(), k, strict=True)),
                repeated=int(k[2:] == ("1", "1")),
            )
            for p, t in [("sparse", r), ("fine", s)]:
                for f in (
                    "result",
                    "active_s",
                    "at_zero",
                    "estimate_bias",
                    "short_deg",
                    "error_deg",
                    "net_deg",
                    "peak_wz",
                    "peak_heading",
                    "max_xy",
                    "rl_n",
                    "rl_20n",
                    "peak_wheel",
                    "late_deg",
                ):
                    entry[p + "_" + f] = t[f]
            pairs.append(entry)
    if fresh:
        c, new = read(BASE / "stand_extra", "extra")
        physical_extra = physical(BASE / "stand_extra", new)
        check(c["unique"] == 54 and len(physical_extra) == 54, "unseen command count")
        report.append(dict(hz=200, queue="extra", **c))
        for k, values in physical_extra.items():
            counter += values["steps"]
            frames += values["frames"]
    summary = dict(
        by_queue=report,
        physical_steps=counter,
        imu_frames=frames,
        old_failure=sum(r["bad"] for r in report if r["hz"] == 50),
        new_failure=sum(r["bad"] for r in report if r["hz"] == 200),
        new_count=sum(r["unique"] for r in report if r["hz"] == 200),
    )
    return summary, dict(stand_summary=report, stand_pairs=pairs, quadrature=legacy)


if __name__ == "__main__":
    v, t = assess(tuple(sys.argv[1:]) or CONDITIONS, not sys.argv[1:])
    print({k: v for k, v in v.items() if k != "by_queue"})
    for r in v["by_queue"]:
        print(
            r["hz"],
            r["queue"],
            r["bad"],
            round(r["peak_4000"], 5),
            round(r["peak_imu"], 5),
        )
