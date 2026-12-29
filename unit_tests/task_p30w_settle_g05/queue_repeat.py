"""Replay all recorded endpoint, load, timing, displacement, and sensor extrema in MuJoCo."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
from queue_witness import checks
from review import BASE, check, rows, load_trace
from guard_review import ident, detail
from queue_audit import partition
from heading_repeat import verify_row
import fading as selected
import queue_suite
from measure import tl
import numpy as np

FIELDS = "first_error short_error error late_error late_drift relative_error cycle_wz cycle_psi_dot late_wz late_heading pre_peak final_peak max_xy cycle_rl_20n cycle_rl_n cycle_all_n late_peak_rl late_load late_last_ms tail_xy_max fine_release".split()
DEST = BASE / "repeat-extremes"


def keys(bank):
    out = defaultdict(list)
    for name, a in bank.items():
        d = detail(a)
        kk = sorted(d)
        for f in FIELDS:
            k = max(kk, key=lambda i: abs(float(d[i][f])))
            out[k].append(name + "/" + f)
        for k in kk:
            if int(d[k]["extended_failed"]):
                out[k].append(name + "/failure")
    return {k: " ".join(v) for k, v in sorted(out.items())}


def checked(key, r, reason, d):
    z = checks(d, r)
    return dict(
        **{f: r[f] for f in "label sign mu r n g m".split()},
        reason=reason,
        fields=len(r),
        mit=r["final_mit"],
        gyro=r["packet_hash"],
        digest=z["end_digest"],
        angle10=z["late"],
        heading=z["peak_heading"],
        body=z["peak_body"],
        last_active=z["last_active"],
        physics_steps=len(d["body"]),
        samples=len(d["packet"]),
        failed=int(r["extended_failed"]),
    )


def reproduce(task):
    key, r, reason, *path = task
    with selected.activate():
        d, v = queue_suite.trial((selected.NAME, *key))
    verify_row(r, v)
    if path:
        with path[0].open("xb") as f:
            np.savez_compressed(f, **d)
    return checked(key, r, reason, d)


def summarize_rows(a):
    return dict(
        count=len(a),
        fields=min(int(v["fields"]) for v in a),
        extrema=sum(len(r["reason"].split()) for r in a),
        **{"10": max(abs(float(r["angle10"])) for r in a)},
        failed=sum(int(r["failed"]) for r in a),
    )


def jobs(bank, dest):
    selected_keys = keys(bank)
    a, _ = partition(bank)
    q = detail(a)
    return [
        (k, q[k], v, dest / f"run_{i:03d}.npz")
        for i, (k, v) in enumerate(selected_keys.items())
    ]


def review(bank, dest=DEST):
    requested = jobs(bank, dest)
    check({f for f in dest.glob("*.npz")} == {v[3] for v in requested}, "witness set")
    saved = rows(dest / "records.csv")
    for (k, r, reason, p), old in zip(requested, saved, strict=True):
        verify_row(old, checked(k, r, reason, load_trace(p)))
    return summarize_rows(saved)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 31))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    bank = {g: selected.read(g) for g in queue_suite.groups}
    if not args.check:
        DEST.mkdir(exist_ok=False)
        requests = jobs(bank, DEST)
        print("Fresh physical replays", len(requests), flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            a = list(pool.map(reproduce, requests))
        tl.table(DEST / "records.csv", a)
    print(review(bank), flush=True)


if __name__ == "__main__":
    main()
