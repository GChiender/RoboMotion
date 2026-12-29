"""Can earlier development turns identify a motor response edge? Only call the offline estimator."""

from collections import Counter
import argparse, json
import numpy as np
import joint_response as jr
from archived_imu import ca
from review import BASE, rows, check
from measure import tl
from experiment_audit import compare_saved

FOLDER = BASE / "edge_review"
NAMES = ("D02", "D04", "D05", "D06", "D07")
CODES = (
    "estimated",
    "ambiguous_command",
    "no_effective_change",
    "preexisting_motion",
    "opposite_motion",
    "quality_boundary",
    "insufficient_baseline",
    "truncated",
    "no_response",
)


def mark(w, lo, hi):
    t = w["target_send_ns"]
    x = w["target"]
    names = w["joint_names"]
    cols = jr._columns(w["target_fields"], jr.CONTROL)
    c = x[:, :, cols]
    check(
        len(names) == len(set(names)) == 16
        and c.shape == (len(t), 16, 6)
        and np.isfinite(c).all()
        and np.all(np.diff(t) > 0),
        "control stream",
    )
    # A superset of potential onsets. No heartbeats. Simultaneous fields count once.
    hits = np.any(c[1:] != c[:-1], axis=2) & ((t[1:] >= lo) & (t[1:] < hi))[:, None]
    out = []
    for i, j in zip(*np.where(hits)):
        v = i + 1
        k = int(np.argmax(abs(c[v, j] - c[i, j])))
        out.append(
            dict(
                joint=str(names[j]),
                field=jr.CONTROL[k],
                send_ns=int(t[v]),
                mono_ns=int(w["target_mono_ns"][v]),
                onset=True,
                above_deadband=int(np.max(np.abs(c[v, j] - c[i, j])) > 1e-6),
            )
        )
    return out


def scan(name, w, lo, hi, complete):
    changes = mark(w, lo, hi)
    check(not changes or w["target_send_ns"][0] <= lo - jr.BASELINE_NS, "past support")
    req = {"changes": changes, "partial_after": True, "id": name}
    response = jr.estimate_response(w, req)
    index = {(x["joint"], x["send_ns"]): x for x in changes}
    check(len(index) == len(changes) == len(response["joints"]), "missing candidate")
    lines = []
    for row in response["joints"]:
        item = index.pop((row["joint"], row["command_ns"]))
        r = row["real"]
        status = r["status"]
        check(status in CODES, "unclassified edge")
        pair = r["interval_ms"] or ("", "")
        hit = status == "estimated"
        check(
            (not hit and pair[0] == "")
            or (
                hit
                and 0 <= pair[0] <= pair[1] == r["delay_ms"]
                and r["confirmation_ns"] > r["first_feedback_ns"]
            ),
            "bounds",
        )
        lines.append(
            dict(
                name=name,
                joint=row["joint"],
                offset_ms=(row["command_ns"] - lo) * 1e-6,
                above_deadband=item["above_deadband"],
                source_complete=int(complete),
                status=status,
                lower=pair[0],
                upper=pair[1],
                channel=r["channel"] or "",
                eligible=int(complete and hit),
            )
        )
    check(not index, "omitted edge")
    return lines


def window(d, lo, hi):
    w = {k: d[k] for k in ("target_fields", "state_fields", "joint_names")}
    for k in ("target", "state"):
        b = d[k + "_board_ns"]
        i, j = np.searchsorted(b, [lo - 50000000, hi])
        w[k] = d[k][i:j]
        w[k + "_send_ns"] = b[i:j]
        w[k + "_mono_ns"] = d[k + "_host_mono_ns"][i:j]
        check(
            i > 0
            and j < len(b)
            and (np.diff(b[i:j]) > 0).all()
            and b[i] <= lo - jr.BASELINE_NS,
            "window",
        )
    return w


def review():
    d = ca.raw()
    meta = ca.read(ca.METADATA)
    status = {
        r["name"]: r
        for r in rows(BASE / "archived_imu/sources.csv")
        if r["tail_ms"] == "600"
    }
    totals = []
    axes = []
    for name in NAMES:
        x = status[name]
        a, b = meta[int(name[1:]) - 1]["command_intervals"][0]["board_ns"]
        b += 600 * jr.MS
        complete = x["source_status"] == "exported" and not int(x["source_issues"])
        check(complete == (name in ("D02", "D04", "D05")), "source scope")
        w = window(d, a, b)
        trials = scan(name, w, a, b, complete)
        totals.extend(trials)
        for j in w["joint_names"]:
            group = [r for r in trials if r["joint"] == j]
            votes = Counter(t["status"] for t in group)
            axes.append(
                dict(
                    name=name,
                    source_complete=int(complete),
                    joint=str(j),
                    changes=len(group),
                    above_deadband=sum(r["above_deadband"] for r in group),
                    eligible=sum(r["eligible"] for r in group),
                    **{k: votes[k] for k in CODES},
                )
            )
    check(
        len(axes) == 80 and sum(x["changes"] for x in axes) == len(totals), "coverage"
    )
    result = []
    for allowed in (True, False):
        v = [r for r in totals if r["source_complete"] == allowed]
        votes = Counter(r["status"] for r in v)
        result.append(
            dict(
                complete=int(allowed),
                changes=len(v),
                above_deadband=sum(r["above_deadband"] for r in v),
                eligible=sum(r["eligible"] for r in v),
                **{k: votes[k] for k in CODES},
            )
        )
    return result, dict(candidates=totals, by_axis=axes, summary=result)


def verify():
    s, files = review()
    for f, r in files.items():
        compare_saved(FOLDER / (f + ".csv"), r)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--write", action="store_true")
    if p.parse_args().write:
        s, table = review()
        FOLDER.mkdir(exist_ok=False)
        for f, v in table.items():
            tl.table(FOLDER / (f + ".csv"), v)
    else:
        s = verify()
    print(json.dumps(s))
