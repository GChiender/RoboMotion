"""Report matched-duration trajectories separately from obstacle-triggered trials."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def read(root):
    table = root / "rooms.csv"
    meta = json.loads((root / "summary.json").read_text())
    if sha256(table.read_bytes()).hexdigest() != meta["csv_sha256"]:
        raise ValueError("csv digest")
    with table.open(encoding="utf-8-sig") as f:
        rows = {(r["site"], r["action"]): r for r in csv.DictReader(f)}
    if len(rows) != 340 or any(r["result"] != "stopped" for r in rows.values()):
        raise ValueError("Check the failures in rooms.csv before comparing.")
    return rows


def stats(rows):
    out = {}
    actions = dict.fromkeys(k[1] for k in rows)
    for a in actions:
        group = [r for (_, action), r in rows.items() if action == a]
        stats = {"by_range": sum(r["reason"] == "range" for r in group)}
        for field in ("dx_m", "dy_m", "yaw_deg", "clearance_m", "after_stop_peak_m", "confirm_delay_ms"):
            vals = [float(r[field]) for r in group]
            stats[field] = [min(vals), max(vals)]
        stats["clipped_axis_steps"] = sum(int(r["clipped_axis_steps"]) for r in group)
        out[a] = stats
    return out


def matched(root, row):
    """Project Δxy into the pre-command frame. Inspect turning rate after first second."""
    with np.load(root / f'{row["site"]}_{row["action"]}.npz') as f:
        p, vel, cmd, t = (f[k] for k in ("pose", "state_vel", "command", "cmd_ms"))
        first = np.flatnonzero(t == 0)[0]
        x, y, _, w, i, j, k = p[first-1]
        theta = np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k))
        dx, dy = p[-1, :2]-[x, y]
        result = {"dx_body_m": dx*np.cos(theta)+dy*np.sin(theta),
                  "dy_body_m": dy*np.cos(theta)-dx*np.sin(theta),
                  "yaw_deg": float(row["yaw_deg"])}
        if row["action"] in ("ccw", "cw", "arc-left", "arc-right"):
            moving = (t >= 1000) & (t < 3000)
            result["mean_yaw_rate_rad_s"] = vel[moving, 5].mean()
            result["std_yaw_rate_rad_s"] = vel[moving, 5].std()
        return result, cmd


def compare(old, new):
    base, v2 = read(old), read(new)
    if base.keys() != v2.keys():
        raise ValueError("different layout matrices")
    out = {"v01": stats(base), "v02": stats(v2), "matched_3s": {}}
    for action in ("left", "right", "ccw", "cw", "arc-left", "arc-right"):
        same = [k for k in base if k[1] == action and
                base[k]["stop_ms"] == v2[k]["stop_ms"] == "3000"]
        if not same:
            out["matched_3s"][action] = None
            continue
        # Repeat environments without contact have identical mechanics. One paired trace suffices.
        key = same[0]
        a, first = matched(old, base[key])
        b, second = matched(new, v2[key])
        if not np.array_equal(first, second):
            raise ValueError("unmatched velocity inputs")
        out["matched_3s"][action] = dict(sites=len(same), example=key[0], v01=a, v02=b)
    return out


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
