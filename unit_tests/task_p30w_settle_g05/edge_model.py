"""Replay the only independently detectable wheel starts in the archived development turns."""

from itertools import product
from hashlib import sha256
from types import SimpleNamespace
from collections import Counter
import json, argparse
import numpy as np
from archived_edges import ca, jr, window, mark, FOLDER
from review import BASE, rows, check, load_trace
from experiment_audit import compare_saved
from measure import tl
from delay_check import CONDITIONS, delays
import brake_native as plant

DEST = BASE / "edge_model"
MS = jr.MS
STEP = plant.STEP
N = plant.N
LIMIT = 4.0
KEYS = ("name", "mu", "queue", "pre_ms")
EVENTS = ("D02", "D05")


def cases():
    return list(product(EVENTS, (0.5, 0.7, 0.9), CONDITIONS, (0, 200)))


def paired(real, pred):
    a = dict(
        screen="unmeasured",
        lower_delta_ms="",
        upper_delta_ms="",
        delta_ms="",
        point_inside="",
    )
    for q in (real, pred):
        if q["status"] == "estimated":
            lo, hi = q["interval_ms"]
            check(
                np.isfinite([lo, hi]).all()
                and 0 <= lo <= hi == q["delay_ms"]
                and q["channel"] in ("q", "dq"),
                "interval",
            )
    if any(r["status"] != "estimated" for r in (real, pred)):
        return a
    if real["channel"] != pred["channel"]:
        return dict(a, screen="different_channel")
    x, y = real["interval_ms"]
    u, v = pred["interval_ms"]
    # Both publication clocks have integral ns. Compare integer bounds to avoid ULP errors at 4 ms.
    xl, xh, ul, uh = (round(t * MS) for t in (x, y, u, v))
    low = ul - xh
    high = uh - xl
    point = uh - xh
    d = LIMIT * MS
    status = (
        "inside"
        if max(abs(low), abs(high)) <= d
        else "outside"
        if low > d or high < -d
        else "overlap"
    )
    return dict(
        screen=status,
        lower_delta_ms=low / MS,
        upper_delta_ms=high / MS,
        delta_ms=point / MS,
        point_inside=int(abs(point) <= d),
    )


def source():
    original = ca.raw()
    aligned, _ = plant.checked_data()
    meta = ca.read(ca.METADATA)
    order = [list(original["joint_names"]).index(j) for j in aligned["joint_names"]]
    check(sorted(order) == list(range(16)), "axes")
    for stream in ("target", "state"):
        check(
            np.array_equal(aligned[stream], original[stream][:, order])
            and np.array_equal(
                aligned[stream + "_board_ns"], original[stream + "_board_ns"]
            ),
            "unmatched axis or time",
        )
    check(N * STEP == 600 * MS and STEP == 500000, "grid")
    candidates = rows(FOLDER / "candidates.csv")
    evidence = {}
    for r in candidates:
        if int(r["eligible"]):
            check(
                r["name"] in EVENTS
                and r["joint"].endswith("_foot_joint")
                and r["channel"] == "dq"
                and int(r["source_complete"]),
                "eligibility",
            )
            evidence[r["name"], r["joint"]] = r
    check(
        len(evidence) == 6 == sum(int(r["eligible"]) for r in candidates),
        "eligibility changed",
    )
    inputs = {}
    for name in EVENTS:
        t = int(meta[int(name[1:]) - 1]["command_intervals"][0]["board_ns"][0])
        w = window(original, t, t + 600 * MS)
        for tag in ("imu", "state", "target"):
            ts = aligned[tag + "_board_ns"]
            sl = slice(
                np.searchsorted(ts, t - 210 * MS) - 1,
                np.searchsorted(ts, t + 600 * MS) + 1,
            )
            plant.tl.real.check_clock(ts[sl], tag)
            plant.tl.real.check_values(aligned[tag][sl], tag)
        full = mark(w, t, t + 600 * MS)
        live = [
            r
            for r in full
            if (name, r["joint"]) in evidence
            and round(float(evidence[name, r["joint"]]["offset_ms"]) * MS)
            == r["send_ns"] - t
        ]
        check(
            len(live) == (4 if name == "D02" else 2)
            and len(set(r["send_ns"] for r in live)) == 1,
            "edge pairing",
        )
        inputs[name] = (w, t, dict(id=name, changes=live, partial_after=True))
    return aligned, inputs, evidence


def replay(src, k):
    name, mu, queue, lag = k
    check(k in cases(), "unlisted input")
    raw, inputs, ref = src
    t = inputs[name][1]
    d, info = plant.trial(raw, SimpleNamespace(t=t, edge=t), mu, queue, lag, "board")
    check(info["origin_ns"] == t and info["initial_ns"] == t - lag * MS, "start clock")
    return dict(
        t_ns=t + np.arange(N + 1, dtype=np.int64) * STEP,
        pose=d["pose"],
        applied=d["u"],
        saturated=d["clips"],
        pre=d["pre_saturated"],
        initial=d["init"],
        applied_sha=np.array(info["applied_sha"]),
        idx_sha=np.array(info["sample_sha"]),
    )


def measure(src, k, z):
    name, mu, queue, lag = k
    check(k in cases(), "unlisted input")
    raw, inputs, ref = src
    w, t, req = inputs[name]
    stamps = z["t_ns"]
    check(
        stamps.dtype == np.int64
        and np.array_equal(stamps, t + np.arange(N + 1) * STEP)
        and z["pose"].shape == (N + 1, 35)
        and np.isfinite(z["pose"]).all()
        and z["saturated"].shape == (N, 16)
        and z["saturated"].dtype == bool
        and z["pre"].shape == (16,),
        "native trace",
    )
    # Compute each command position independently from the stored board schedule.
    issue = np.arange(t - lag * MS, t + 600 * MS, STEP, dtype=np.int64)
    refs = issue[:, None] - np.rint(delays(queue)[None, :] * MS).astype(np.int64)
    board = raw["target_board_ns"]
    ix = np.searchsorted(board, refs, side="right") - 1
    check((ix >= 0).all() and np.max(refs - board[ix]) <= 4 * MS, "gap")
    expected = raw["target"][ix, np.arange(16), :6]
    check(
        np.array_equal(expected[-N:], z["applied"])
        and str(z["applied_sha"]) == sha256(expected.tobytes()).hexdigest()
        and str(z["idx_sha"]) == sha256(ix.tobytes()).hexdigest(),
        "applied schedule",
    )
    sim = dict(
        joint_names=raw["joint_names"],
        t_ns=stamps,
        q=z["pose"][:, :16],
        dq=z["pose"][:, 16:32],
    )
    estimates = jr.estimate_response(w, req, sim)
    out = []
    for r in estimates["joints"]:
        joint = r["joint"]
        a = r["real"]
        b = r["sim"]
        old = ref[name, joint]
        check(
            a["status"] == "estimated"
            and a["channel"] == old["channel"]
            and a["interval_ms"] == [float(old[f]) for f in ("lower", "upper")]
            and r["command_ns"] == t + round(float(old["offset_ms"]) * MS),
            "real edge changed",
        )
        pair = paired(a, b)
        lower, upper = b["interval_ms"] or ("", "")
        end = max(
            a["confirmation_ns"], b.get("confirmation_ns") or a["confirmation_ns"]
        )
        last = stamps[:-1] < end
        out.append(
            dict(
                **dict(zip(KEYS, k, strict=True)),
                joint=joint,
                offset_ms=old["offset_ms"],
                channel=a["channel"],
                real_lower=a["interval_ms"][0],
                real_upper=a["interval_ms"][1],
                model_status=b["status"],
                model_channel=b.get("channel") or "",
                model_lower=lower,
                model_upper=upper,
                **pair,
                pre_clips=int(z["pre"].sum()),
                clips_to_confirmation=int(z["saturated"][last].sum()),
                clips_all=int(z["saturated"].sum()),
                command_sha=str(z["applied_sha"]),
                state_sha=sha256(z["pose"].tobytes()).hexdigest(),
            )
        )
    check(len(out) == len(req["changes"]), "pair count")
    return out


def filename(k):
    return DEST / ("_".join(map(str, k)) + ".npz")


def counts(items):
    out = []
    for mode in ("all", "nominal", "D02", "D05", *CONDITIONS[1:]):
        group = [r for r in items if mode == "all" or mode in (r["queue"], r["name"])]
        x = [r for r in group if r["point_inside"] != ""]
        freq = Counter(r["screen"] for r in group)
        out.append(
            dict(
                group=mode,
                n=len(group),
                paired=len(x),
                **{
                    f: freq[f]
                    for f in (
                        "inside",
                        "outside",
                        "overlap",
                        "different_channel",
                        "unmeasured",
                    )
                },
                point_inside=sum(v["point_inside"] for v in x),
                before_or_during_clip=sum(
                    bool(v["pre_clips"] or v["clips_to_confirmation"]) for v in group
                ),
                any_clip=sum(bool(v["pre_clips"] or v["clips_all"]) for v in group),
                max_point_ms=max((abs(r["delta_ms"]) for r in x), default=""),
            )
        )
    return out


def review(write=False):
    src = source()
    if write:
        DEST.mkdir(exist_ok=False)
    a = []
    for k in cases():
        if write:
            z = replay(src, k)
            measure(src, k, z)
            with filename(k).open("xb") as f:
                np.savez_compressed(f, **z)
        a.extend(measure(src, k, load_trace(filename(k))))
    check(
        len(a) == 288 and set(DEST.glob("*.npz")) == {filename(k) for k in cases()},
        "coverage",
    )
    s = counts(a)
    standard = [
        r for r in a if r["mu"] == 0.7 and r["queue"] == "nominal" and not r["pre_ms"]
    ]
    check(len(standard) == 6, "reference")
    for name, table in [("pairs", a), ("summary", s), ("standard", standard)]:
        path = DEST / (name + ".csv")
        if write:
            tl.table(path, table)
        compare_saved(path, table)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--write", action="store_true")
    print(json.dumps(review(p.parse_args().write)[:2]))
