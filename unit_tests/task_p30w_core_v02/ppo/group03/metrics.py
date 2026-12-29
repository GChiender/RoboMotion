"""G03 reference-aligned reporting. Only reads the archived observations."""

import csv
import json
from statistics import fmean
import sys

import numpy as np

from group02 import compare as m
from group02.run import digest, ensure, write
from group03.replay import ROOT, REPLAY, g2, verified_inputs


def match(table):
    for d in table.values():
        m.aligned(d, table["analytic"])


def components(error):
    center = error.mean(1, keepdim=True)
    variance = float((error - center).square().mean())
    bias2 = float(center.square().mean())
    mse = float(error.square().mean())
    ensure(abs(variance + bias2 - mse) < 1e-12, "bias decomposition")
    return dict(mse=mse, squared_bias=bias2, variance=variance)


def projection(error):
    # Three existing gait harmonics, no frequency selection or removal of difficult segments.
    t = np.arange(error.shape[1], dtype=float) * 0.02
    phase = 2 * np.pi * t[:, None] * np.arange(1, 4) * 1.9
    design = np.column_stack([np.sin(phase), np.cos(phase)])
    design -= design.mean(0)
    obs = error.numpy().T.copy()
    obs -= obs.mean(0)
    coeff, _, rank, _ = np.linalg.lstsq(design, obs, rcond=None)
    ensure(rank == 6, "degenerate gait fit")
    fitted = design @ coeff
    signal = float(np.mean(fitted**2))
    other = float(np.mean((obs - fitted) ** 2))
    variance = float(np.mean(obs**2))
    ensure(abs(variance - signal - other) < 1e-12, "variance decomposition")
    return dict(
        ripple_fraction=signal / variance if variance > 0 else None,
        fit_mse=signal,
        residual_mse=other,
        amplitude_by_command=np.hypot(coeff[:3], coeff[3:]).T.tolist(),
    )


def delta(rows, control):
    changes = m.paired(rows, control)
    return dict(
        mean={key: fmean(row[key] for row in changes) for key in m.METRICS},
        better=sum(row[m.WZ] < 0 for row in changes),
        equal=sum(row[m.WZ] == 0 for row in changes),
        worse=sum(row[m.WZ] > 0 for row in changes),
        per_command=changes,
    )


def summarize(rows):
    return dict(
        **m.summary(rows),
        mean_cost=-fmean(x["total_return"] for x in rows),
        per_command=rows,
    )


def evaluate():
    verified_inputs()
    sources = {}
    old = m.regressions(g2.ROOT, g2.p.COMMANDS, sources)
    current = m.regressions(ROOT, g2.p.COMMANDS, sources)
    ensure(2 in current and 2 in old and old[0][0] == current[0][0], "need paired R2")
    six = {"analytic": summarize(old[0][0])}
    for code, runs in [("g02", old), ("g03", current)]:
        for index, (rows, data) in runs.items():
            m.aligned(data, old[0][1])
            if index > 0:
                six[f"{code}_r{index}"] = dict(
                    **summarize(rows), vs_analytic=delta(rows, old[0][0])
                )
    six["g03_r2"]["vs_g02_r2"] = delta(current[2][0], old[2][0])
    replay_start = json.loads((REPLAY / "start.json").read_text())
    replay_end = json.loads((REPLAY / "end.json").read_text())
    ensure(
        replay_start["step"] == 36
        and replay_start["script_sha256"] == digest(ROOT / "replay.py"),
        "replay runner",
    )
    ensure(
        replay_end["paired"] and replay_end["sha256"] == digest(REPLAY / "g03.pt"),
        "replay hash",
    )
    evidence = {
        name: m.load(folder / f"{name}.pt", sources)
        for name, folder in [
            ("analytic", g2.ROOT / "holdout"),
            ("g02", g2.ROOT / "holdout"),
            ("g03", REPLAY),
        ]
    }
    match({k: v["data"] for k, v in evidence.items()})
    table = {}
    diagnostic = {}
    for name, value in evidence.items():
        data = value["data"]
        rows = m.rows(data, value["end_pose"], g2.RESERVED)
        table[name] = rows
        err = (data["velocity"] - data["shaped"])[:, :, 2].double()
        diagnostic[name] = dict(
            **components(err), **projection(err), signed_mean=err.mean(1).tolist()
        )
    arcs = {}
    for label, sgn in [("all", 0), ("left", 1), ("right", -1)]:
        subset = {
            k: [r for r in v if not sgn or sgn * r["command"][2] > 0]
            for k, v in table.items()
        }
        ensure(
            all(len(rows) == (4 if sgn else 8) for rows in subset.values()),
            "directions",
        )
        arcs[label] = {k: summarize(rows) for k, rows in subset.items()}
        for ref in ("analytic", "g02"):
            arcs[label]["g03_vs_" + ref] = delta(subset["g03"], subset[ref])
    # Confirm G02 and analytic comparison data still agree with their archived scores.
    old_report = json.loads((g2.ROOT / "comparison.json").read_text())
    for k in ("analytic", "g02"):
        for region in arcs:
            ensure(
                arcs[region][k]["mean"] == old_report["holdout"][region][k]["mean"],
                "reference score drift",
            )
    return dict(
        six=six, arc_regression=arcs, diagnostic=diagnostic, source_sha256=sources
    )


def export_rows(report):
    rows = []
    for name, record in report["six"].items():
        rows.extend(
            dict(test="original6", checkpoint=name, **row)
            for row in record["per_command"]
        )
    for name in ("analytic", "g02", "g03"):
        for row in report["arc_regression"]["all"][name]["per_command"]:
            label = "left" if row["command"][2] > 0 else "right"
            rows.append(
                dict(
                    test="arc8",
                    checkpoint=name if name == "analytic" else name + "_r2",
                    motion=label,
                    **row,
                )
            )
    return rows


def fields(rows):
    # Old regression archives may omit a motion label on the first rows.
    return list(dict.fromkeys(key for row in rows for key in row))


def csv_matches(report, file):
    rows = export_rows(report)
    reader = csv.DictReader(file)
    header = fields(rows)
    expected = [{k: str(row.get(k, "")) for k in header} for row in rows]
    return reader.fieldnames == header and list(reader) == expected


def save(report):
    rows = export_rows(report)
    with (ROOT / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields(rows))
        writer.writeheader()
        writer.writerows(rows)
    write(ROOT / "comparison.json", report)


if __name__ == "__main__":
    result = evaluate()
    if sys.argv[1:] == ["--save-local"]:
        save(result)
    if (ROOT / "comparison.csv").exists() or sys.argv[1:] == ["--verify"]:
        with (ROOT / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
            ensure(csv_matches(result, f), "comparison CSV mismatch")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
