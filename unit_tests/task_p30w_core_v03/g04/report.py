"""Paired G04 scores, read only. Includes all directions and rejected steps."""

import json
import sys
from pathlib import Path
from statistics import fmean
import torch
from . import review as r
from .experiment import (
    ROOT,
    OLD,
    SNAP,
    PREFLIGHT,
    g2,
    compare as c,
    metadata,
    digest,
    read,
    write,
    ensure,
    recheck,
)
from group03 import metrics

FINAL = "0671a375f9b3a120e4264fed4596e054d281600152a04a2a4592e9ec149c38e0"
END = "564f7eb43ef95b49e7385025e67d45c32a53dc861d789ca63af7b5da75c2e452"
ORDER = ["v02", "g03", "v031", "g04"]
OUTPUT = ROOT / "comparison"


def group(rows, ref, arc):
    ensure(len(rows) == len(ref) == (8 if arc else 6), "incomplete")
    paired = c.paired(rows, ref)
    ensure(
        [tuple(t["command"]) for t in rows]
        == list(g2.RESERVED if arc else g2.p.COMMANDS),
        "layout",
    )
    out = c.summary(rows)
    out.update(
        n=len(rows),
        improved_wz=sum(d[c.WZ] < 0 for d in paired),
        mean_return=fmean(d["total_return"] for d in rows),
        max_added_step=max(
            max(d[k]) for k in ("clips_by_axis", "stop_clips_by_axis") for d in paired
        ),
    )
    if arc:
        out.update(
            left=fmean(d[c.WZ] for d in rows if d["command"][2] > 0),
            right=fmean(d[c.WZ] for d in rows if d["command"][2] < 0),
        )
    else:
        out.update(
            spin=fmean(d[c.WZ] for d in rows[:2]),
            lateral_stop_forward_abs_mm=[r["abs_x_stop_mm"] for r in rows[2:4]],
        )
    return out


def verify_evaluation():
    audit = metadata(ROOT / "audit_final.json")
    ensure(
        digest(ROOT / "audit_final.json") == FINAL
        and json.loads(json.dumps(r.verify())) == audit,
        "final verification",
    )
    prev = metadata(ROOT / "audit.json")
    ensure(
        digest(ROOT / "review_initial.py.txt") == prev.pop("source"),
        "initial verification",
    )
    ensure(
        prev == {k: v for k, v in audit.items() if k != "source"}, "audit discrepancy"
    )
    start = metadata(r.EIGHT / "start.json")
    end = metadata(r.EIGHT / "end.json")
    source = audit["checkpoint"]
    ensure(
        start["step"] == 36
        and source == start["source"]
        and start["script"] == audit["source"],
        "holdout identity",
    )
    ensure(tuple(map(tuple, start["commands"])) == g2.RESERVED, "eval order")
    ensure(
        digest(r.EIGHT / "end.json") == END
        and end["sha256"] == digest(r.EIGHT / "g04.pt"),
        "score integrity",
    )
    ensure(
        end["deterministic"] == 1200
        and end["explore"] == end["updates"] == 0
        and len(end["history"]) == 8,
        "eval scope",
    )
    return audit


def paired_trajectories(arc):
    out = {}
    active = SNAP / "candidate-1.pt"
    base = SNAP / "behavior-0.pt"
    other = OLD / "snapshots/candidate-1.pt"
    if arc:
        targets = [
            g2.ROOT / "holdout/analytic.pt",
            OLD / "regression8/g03.pt",
            PREFLIGHT / "eight.pt",
            r.EIGHT / "g04.pt",
        ]
    else:
        targets = [OLD / "snapshots/baseline.pt", other, SNAP / "baseline.pt", active]
    for k, p, model in zip(ORDER, targets, [base, other, base, active], strict=True):
        obj = read(p)
        batch = obj["data"]
        if arc and k in ("g03", "g04"):
            ensure(obj["source"] == digest(model), "model source")
        if k == "g04" and arc:
            recorded = metadata(r.EIGHT / "end.json")["history"]
            poses = torch.tensor([d["end_pose"] for d in recorded], dtype=torch.double)
            ensure(
                torch.equal(obj["end_pose"], poses)
                and all(not d["sample"] for d in recorded),
                "episode log",
            )
        r.a.check_data(
            r.a.network(read(model)["net"]),
            batch,
            g2.RESERVED if arc else g2.p.COMMANDS,
            False,
        )
        c.aligned(batch, out["v02"]["data"] if out else batch)
        if k == "v031" and arc:
            r.run.identical(out["v02"]["data"], batch)
        out[k] = obj
    return out


def compare():
    audit = verify_evaluation()
    study = {}
    table = []
    for condition, arc in (("original6", False), ("arc8", True)):
        commands = g2.RESERVED if arc else g2.p.COMMANDS
        traj = paired_trajectories(arc)
        scores = {
            k: c.rows(o["data"], o["end_pose"], commands) for k, o in traj.items()
        }
        summary = {k: group(v, scores["v031"], arc) for k, v in scores.items()}
        if arc:
            ensure(
                all(
                    summary["g04"][k] == val
                    for k, val in metadata(r.EIGHT / "end.json")["summary"].items()
                ),
                "score mismatch",
            )
        detail = {}
        for k, items in scores.items():
            baseline = scores["v031" if k in ("v031", "g04") else "v02"]
            dif = c.paired(items, baseline)
            batch = traj[k]["data"]
            error = batch["velocity"] - batch["shaped"]
            vals = dict(
                axes=list(r.run.Controller.names),
                max_abs_residual=batch["delta"].abs().amax((0, 1)).tolist(),
                cost_sums=batch["costs"].sum((0, 1)).tolist(),
                yaw_mse=metrics.components(error[:, :, 2]),
                per_command=items,
                difference=dif,
            )
            if arc:
                vals["yaw_periodic_1p9"] = metrics.projection(error[:, :, 2])
            detail[k] = vals
            for j, (item, delta) in enumerate(zip(items, dif, strict=True)):
                cmd = item["command"]
                flat = dict(
                    set=condition, model=k, index=j + 1, vx=cmd[0], vy=cmd[1], wz=cmd[2]
                )
                flat.update(
                    {
                        key: v
                        for key, v in item.items()
                        if key != "command" and not isinstance(v, list)
                    }
                )
                flat.update({"delta_" + key: delta[key] for key in c.METRICS})
                for axis, count, stop in zip(
                    r.run.Controller.names,
                    item["clips_by_axis"],
                    item["stop_clips_by_axis"],
                    strict=True,
                ):
                    flat[axis + "_drive"] = count
                    flat[axis + "_brake"] = stop
                table.append(flat)
        study[condition] = dict(summary=summary, details=detail)
    curves = study["arc8"]["summary"]
    main = curves["g04"]["mean"][c.WZ]
    base_w = curves["v031"]["mean"][c.WZ]
    six = study["original6"]["summary"]
    improves = main < base_w
    regress = all(
        six["g04"]["mean"][m] <= six["v031"]["mean"][m] for m in c.METRICS
    ) and all(
        s["g04"]["stop_ok"] and s["g04"]["max_added_step"] <= 0 for s in (curves, six)
    )
    gate = dict(
        mean_delta=main - base_w,
        relative_percent=100 * (main / base_w - 1),
        primary_improved=improves,
        delta_vs_G03=main - curves["g03"]["mean"][c.WZ],
        six_nonregression=regress,
        end=metadata(ROOT / "end.json")["status"],
    )
    gate["eligible"] = r.allowed(gate["end"], improves, regress)
    return dict(
        results=study,
        gate=gate,
        step=36,
        audit_sha=FINAL,
        holdout_sha=END,
        scores_script=digest(Path(__file__)),
        stop=audit["rejected"],
        partial_diagnostics=audit["rejected_profile"],
    ), table


def main():
    obj, table = compare()
    if sys.argv[1:] == ["--save"]:
        OUTPUT.mkdir(exist_ok=False)
        recheck.original.table(OUTPUT / "G04逐指令对照.csv", table)
        write(OUTPUT / "scores.json", obj)
        k = metadata(ROOT / "audit_final.json")
        items = []
        for row in [
            *k["rates"],
            dict(
                step=48,
                round=3,
                epoch=2,
                mini=6,
                sample_kl=k["rejected"]["sample_kl"],
                analytic_kl=k["rejected"]["analytic_kl"],
                lr=None,
            ),
        ]:
            items.append(dict(**row, accepted=row["step"] <= 47))
        recheck.original.table(OUTPUT / "G04逐步更新.csv", items)
        write(OUTPUT / "hashes.json", {f.name: digest(f) for f in OUTPUT.iterdir()})
    else:
        for name, sha in metadata(OUTPUT / "hashes.json").items():
            ensure(digest(OUTPUT / name) == sha, name)
        ensure(
            metadata(OUTPUT / "scores.json") == json.loads(json.dumps(obj)),
            "re-evaluation",
        )
    print(obj["gate"])
    for condition in ("original6", "arc8"):
        for k, values in obj["results"][condition]["summary"].items():
            print(
                condition,
                k,
                values["mean"][c.WZ],
                values.get("lateral_stop_forward_abs_mm"),
                values["mean_return"],
            )


if __name__ == "__main__":
    main()
