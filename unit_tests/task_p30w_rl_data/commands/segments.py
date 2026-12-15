"""Use request signs to delimit board-time intervals, independent of human clip titles."""

import csv
import gzip
import json

import numpy as np

from readback import BASE, OUT, ROOT, TOPIC, require, sha

GAP = 100_000_000


def dump(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def desc(code):
    return "+".join(
        (("前进", "左横移", "左旋")[i] if n > 0 else ("后退", "右横移", "右旋")[i])
        for i, n in enumerate(code)
        if n
    )


def segment(a, labels):
    state = np.sign(a["v"]).astype(int)
    gaps = (np.diff(a["board"]) > GAP) | (np.diff(a["board"]) <= 0)
    changes = (
        np.any(state[1:] != state[:-1], axis=1) | (labels[1:] != labels[:-1]) | gaps
    )
    stops = np.r_[0, np.flatnonzero(changes) + 1, len(a)]
    for i, j in zip(stops, stops[1:]):
        if not state[i].any():
            continue
        end = j if j < len(a) and not gaps[j - 1] else j - 1
        yield i, j, end, desc(state[i])


def label(root, a, marks):
    tags = np.full(len(a), "", dtype="<U160")
    for pattern, group in [
        ("分动作数据/*/manifest.json", "分动作数据"),
        ("自动补录/*/data/manifest.json", "自动补录"),
        ("按动作/*/manifest.json", "按动作"),
    ]:
        origin = BASE / "P30W_动作整理" / root.name if group == "按动作" else root
        for f in sorted(origin.glob(pattern)):
            z = json.loads(f.read_bytes())
            require(
                z["session"] == str(root)
                and z["time_basis"] == "host_monotonic_ns_[start,end)",
                "clock or source",
            )
            mask = (a["host"] >= z["start_ns"]) & (a["host"] < z["end_ns"])
            v = a["v"][mask]
            x, y, w = (v != 0).T
            tag = group + "/" + z["name"]
            if (tags[mask] != "").any():
                raise ValueError("overlapping markers")
            tags[mask] = tag
            execution = (
                json.loads((f.parents[1] / "trial.json").read_bytes())[
                    "execution_status"
                ]
                if group == "自动补录"
                else ""
            )
            export = f.parent / "arbitrated_se2.jsonl.gz"
            if export.exists():
                with gzip.open(export, "rt") as stream:
                    rec = [json.loads(line) for line in stream]
                require(
                    [r["send_time_ns"] for r in rec] == list(a["board"][mask]),
                    "clock audit " + tag,
                )
                require(
                    np.array_equal(
                        np.array([[r["x"], r["y"], r["yaw"]] for r in rec]).reshape(
                            -1, 3
                        ),
                        v,
                    ),
                    "payload " + tag,
                )
            marks.append(
                dict(
                    path=str(f),
                    session=root.name,
                    label=tag,
                    export_status=z["status"],
                    execution=execution,
                    export_compared=int(export.exists()),
                    total=len(v),
                    active=int((x | y | w).sum()),
                    x=int(x.sum()),
                    y=int(y.sum()),
                    yaw=int(w.sum()),
                    xy=int((x & y).sum()),
                    x_yaw=int((x & w).sum()),
                    y_yaw=int((y & w).sum()),
                )
            )
    return tags


def main():
    marks = []
    segments = []
    sessions = []
    gaps = []
    with np.load(OUT / "arbitration.npz", allow_pickle=False) as payload:
        for name, a in payload.items():
            root = ROOT / name
            device = json.loads((root / "session.json").read_bytes())
            status = json.loads((root / "capture.json").read_bytes())
            require(len(a) == status["frames"][TOPIC], "count")
            labels = label(root, a, marks)
            diff = np.diff(a["board"])
            breaks = np.flatnonzero((diff <= 0) | (diff > GAP))
            for i in breaks:
                gaps.append(
                    dict(
                        path=str(root / "raw" / f"{a['file'][i]:06d}.jsonl.gz"),
                        session=name,
                        prev_board_ns=a["board"][i],
                        next_board_ns=a["board"][i + 1],
                        gap_ms=diff[i] / 1e6,
                        near_active=int(np.any(a["v"][i : i + 2] != 0)),
                    )
                )
            active = np.any(a["v"] != 0, axis=1)
            n = 0
            count = 0
            for i, j, e, kind in segment(a, labels):
                v = a["v"][i:j]
                t = a["board"]
                x, y, w = np.sign(v[0]).astype(int)
                record = dict(
                    path=str(root / "raw" / f"{a['file'][i]:06d}.jsonl.gz"),
                    line_1based=a["line"][i],
                    session=name,
                    capture_id=device["capture_id"],
                    device=device["device"],
                    session_state=status["state"],
                    kind=kind,
                    sign_x=x,
                    sign_y=y,
                    sign_yaw=w,
                    board_start_ns=t[i],
                    board_end_ns=t[e],
                    bounded=int(e == j),
                    duration_s=(t[e] - t[i]) / 1e9,
                    packets=j - i,
                    max_gap_ms=max(diff[i:e], default=0) / 1e6,
                    distinct=len(np.unique(v, axis=0)),
                    marker=labels[i] or "未标记",
                    last_shard=a["file"][j - 1],
                    last_line=a["line"][j - 1],
                )
                for k, axis in enumerate(["x", "y", "yaw"]):
                    record[axis + "_min"] = min(v[:, k])
                    record[axis + "_max"] = max(v[:, k])
                segments.append(record)
                n += j - i
                count += 1
            require(n == active.sum(), "lost active")
            sessions.append(
                dict(
                    path=str(root / "session.json"),
                    session=name,
                    state=status["state"],
                    shards=len(list((root / "raw").glob("*.jsonl.gz"))),
                    partial=len(list((root / "raw").glob("*.partial"))),
                    commands=len(a),
                    active=n,
                    segments=count,
                    gaps=len(breaks),
                    session_sha256=sha(root / "session.json"),
                )
            )
    for name, rows in [
        ("sessions", sessions),
        ("segments", segments),
        ("gaps", gaps),
        ("markers", marks),
    ]:
        dump(name + ".csv", rows)
        print(name, len(rows))
    for key in sorted({r["kind"] for r in segments}):
        z = [r for r in segments if r["kind"] == key]
        print(
            key,
            len(z),
            sum(r["packets"] for r in z),
            round(sum(r["duration_s"] for r in z), 3),
            round(max(r["duration_s"] for r in z), 3),
        )
    for r in segments:
        if r["sign_x"] and r["sign_yaw"]:
            print(r)


if __name__ == "__main__":
    main()
