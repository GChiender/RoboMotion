"""CPU-only deterministic metrics for the pre-registered G02 comparison."""

import argparse
import csv
from hashlib import sha256
import json
from math import atan2, cos, sin
from pathlib import Path
from statistics import fmean

import torch

HERE = Path(__file__).resolve().parent
NAMES = ("原地左转", "原地右转", "左横移", "右横移", "行进左转", "行进右转")
METRICS = ("vx_rmse_m_s", "vy_rmse_m_s", "wz_rmse_rad_s")
WZ = METRICS[2]
MODELS = ("analytic", "g01", "g02")


def offset_mm(end, origin):
    """xy in the heading frame just before the command. MuJoCo quaternion is wxyz."""
    w, x, y, z = origin[3:7].tolist()
    a = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = ((end[:2] - origin[:2]) * 1000.0).tolist()
    return dx * cos(a) + dy * sin(a), dy * cos(a) - dx * sin(a)


def rows(data, pose, commands):
    n = len(commands)
    expected = torch.tensor(commands, dtype=data["observation"].dtype)[
        :, None, :
    ].expand(n, 150, 3)
    if not torch.equal(data["observation"][:, :, -3:], expected):
        raise ValueError("wrong command sequence")
    if (
        data["sampled"].any()
        or data["truncated"].any()
        or not torch.equal(
            data["terminated"], (torch.arange(150) == 149).expand(n, 150)
        )
    ):
        raise ValueError("need complete, deterministic episodes")
    if pose.shape != (n, 7) or any(
        not torch.isfinite(x).all() for x in (pose, *data.values())
    ):
        raise ValueError("missing or invalid values")
    for key, shape in dict(
        velocity=(n, 150, 3),
        shaped=(n, 150, 3),
        reward=(n, 150),
        saturation=(n, 150, 16),
        stop_saturation=(n, 16),
        stop=(n, 6),
        state=(n, 150, 45),
        initial=(n, 45),
    ).items():
        if data[key].shape != shape:
            raise ValueError(f"bad shape: {key}")
    rms = (data["velocity"] - data["shaped"]).double().square().mean(dim=1).sqrt()
    drive = data["saturation"].sum(1)
    brake = data["stop_saturation"]
    result = []
    for i, cmd in enumerate(commands):
        x, y = offset_mm(data["state"][i, -1], data["initial"][i])
        xs, ys = offset_mm(pose[i], data["initial"][i])
        speed, rate = [float(a.norm()) for a in data["stop"][i].split(3)]
        result.append(
            dict(
                command=list(cmd),
                total_return=float(data["reward"][i].double().sum()),
                **dict(zip(METRICS, rms[i].tolist(), strict=True)),
                x_request_end_mm=x,
                y_request_end_mm=y,
                x_stop_mm=xs,
                y_stop_mm=ys,
                abs_x_stop_mm=abs(xs),
                stop_speed_m_s=speed,
                stop_rate_rad_s=rate,
                stop_ok=speed < 0.03 and rate < 0.06,
                clips=int(drive[i].sum()),
                stop_clips=int(brake[i].sum()),
                clips_by_axis=drive[i].tolist(),
                stop_clips_by_axis=brake[i].tolist(),
            )
        )
    return result


def summary(items):
    worst = max(items, key=lambda row: row[WZ])
    return dict(
        mean={k: fmean(r[k] for r in items) for k in METRICS},
        worst_wz={"command": worst["command"], WZ: worst[WZ]},
        max_stop_speed_m_s=max(r["stop_speed_m_s"] for r in items),
        max_stop_rate_rad_s=max(r["stop_rate_rad_s"] for r in items),
        clips=sum(r["clips"] for r in items),
        stop_clips=sum(r["stop_clips"] for r in items),
        stop_ok=all(r["stop_ok"] for r in items),
    )


def paired(items, ref):
    """Differences in physical units. Negative RMSE deltas improve tracking."""
    result = []
    for a, b in zip(items, ref, strict=True):
        if a["command"] != b["command"]:
            raise ValueError("command order mismatch")
        diff = {
            k: a[k] - b[k]
            for k in (*METRICS, "abs_x_stop_mm", "stop_speed_m_s", "stop_rate_rad_s")
        }
        for key in ("clips_by_axis", "stop_clips_by_axis"):
            diff[key] = [x - y for x, y in zip(a[key], b[key], strict=True)]
        result.append(dict(command=a["command"], **diff))
    return result


def holdout(table):
    pairs = {
        f"g02_vs_{ref}": paired(table["g02"], table[ref]) for ref in ("analytic", "g01")
    }
    result = dict(
        status="measured",
        per_command=[
            dict(
                command=row["command"],
                **{k: v[i] for k, v in {**table, **pairs}.items()},
            )
            for i, row in enumerate(table["analytic"])
        ],
    )
    for name, direction in (("all", 0), ("left", 1), ("right", -1)):
        group = result[name] = {}
        for key, items in {**table, **pairs}.items():
            subset = [
                row
                for row in items
                if not direction or direction * row["command"][2] > 0
            ]
            if len(subset) != (4 if direction else 8):
                raise ValueError("holdout must contain four arcs per direction")
            if key not in pairs:
                group[key] = summary(subset)
            else:
                worst = max(subset, key=lambda r: r[WZ])
                group[key] = dict(
                    mean={k: fmean(r[k] for r in subset) for k in METRICS},
                    worst_wz_delta={"command": worst["command"], WZ: worst[WZ]},
                    wz_improved=sum(r[WZ] < 0 for r in subset),
                    wz_worse=sum(r[WZ] > 0 for r in subset),
                    wz_equal=sum(r[WZ] == 0 for r in subset),
                )
    return result


def aligned(data, reference):
    for key in ("shaped", "initial", "initial_active", "delay_steps"):
        if not torch.equal(data[key], reference[key]):
            raise ValueError(f"unpaired initial or shaped inputs: {key}")
    if not torch.equal(data["observation"][:, 0], reference["observation"][:, 0]):
        raise ValueError("unpaired first observation")


def source(path, hashes):
    hashes[str(path.relative_to(HERE.parent))] = sha256(path.read_bytes()).hexdigest()
    return path


def load(path, hashes):
    return torch.load(source(path, hashes), map_location="cpu", weights_only=True)


def regressions(group, commands, hashes):
    end = json.loads(source(group / "end.json", hashes).read_text())
    accepted = end["passed"]
    if not 0 <= accepted <= 4 or 18 * accepted > end["updates"]:
        raise ValueError("invalid number of complete rounds")
    events = [
        json.loads(line)
        for line in source(group / "events.jsonl", hashes).read_text().splitlines()
    ]
    episodes = [e for e in events if e["kind"] == "episode" and not e["sample"]]
    table = {}
    for i in range(accepted + 1):
        serial = episodes[6 * i : 6 * i + 6]
        if [tuple(e["command"]) for e in serial] != list(map(tuple, commands)) or any(
            e["updates"] != 18 * i for e in serial
        ):
            raise ValueError("wrong deterministic event order")
        pose = torch.tensor([e["end_pose"] for e in serial], dtype=torch.float64)
        name = f"candidate-{i - 1}" if i else "baseline"
        saved = load(group / "snapshots" / f"{name}.pt", hashes)
        if i and {int(s["step"]) for s in saved["opt"]["state"].values()} != {18 * i}:
            raise ValueError("wrong checkpoint step")
        data = saved["data"]
        if i:
            aligned(data, table[0][1])
        records = rows(data, pose, commands)
        for item, motion in zip(records, NAMES, strict=True):
            item["motion"] = motion
        table[i] = records, data
    return table


def compare_holdout(g01, g02, commands, hashes):
    if 2 not in g01 or 2 not in g02:
        return dict(status="missing_accepted_round_2")
    if len(set(map(tuple, commands))) != 8:
        raise ValueError("need eight distinct holdout commands")
    batches = {}
    for model in MODELS:
        saved = load(HERE / "holdout" / f"{model}.pt", hashes)
        data = saved["data"]
        if model == "analytic":
            if torch.count_nonzero(data["delta"]):
                raise ValueError("nonzero residual in analytic holdout")
            reference = data
        else:
            aligned(data, reference)
        pose = torch.as_tensor(saved["end_pose"], dtype=torch.float64)
        batches[model] = rows(data, pose, commands)
    return holdout(batches)


@torch.inference_mode()
def compare():
    hashes = {}
    source(Path(__file__).resolve(), hashes)
    meta = json.loads(source(HERE / "start.json", hashes).read_text())
    plan = source(HERE.parent / "G01复核与G02拟议分组.json", hashes)
    if hashes[plan.name] != meta["plan_sha256"]:
        raise ValueError("changed protocol")
    reserved = json.loads(plan.read_text())["proposal_only"]["excluded_from_training"]
    commands = json.loads(
        source(HERE.parent / "group01/start.json", hashes).read_text()
    )["manifest"]["commands"]
    if not set(map(tuple, reserved)).isdisjoint(
        tuple(x) for batch in meta["schedule"] for x in batch
    ):
        raise ValueError("training and held-out commands overlap")
    g01 = regressions(HERE.parent / "group01", commands, hashes)
    g02 = regressions(HERE, commands, hashes)
    aligned(g01[0][1], g02[0][1])
    if g01[0][0] != g02[0][0]:
        raise ValueError("baseline metrics diverge")
    base = g01[0][0]
    metrics = {
        "analytic": dict(
            **summary(base),
            per_command=base,
            mean_return=fmean(r["total_return"] for r in base),
        )
    }
    for group, table in (("g01", g01), ("g02", g02)):
        for i, (items, _) in table.items():
            if not i:
                continue
            key = f"{group}_r{i}"
            metrics[key] = dict(
                **summary(items),
                per_command=items,
                mean_return=fmean(r["total_return"] for r in items),
                vs_analytic=paired(items, base),
            )
            if group == "g02" and i in g01:
                metrics[key]["vs_g01_same_round"] = paired(items, g01[i][0])
    return dict(
        regression=metrics,
        holdout=compare_holdout(g01, g02, reserved, hashes),
        source_sha256=hashes,
    )


def save(result, body):
    entries = []
    for checkpoint, record in result["regression"].items():
        entries.extend(
            dict(split="regression", checkpoint=checkpoint, **r)
            for r in record["per_command"]
        )
    for pair in result["holdout"].get("per_command", []):
        for model in MODELS:
            entries.append(
                dict(
                    split="holdout",
                    checkpoint=model if model == "analytic" else model + "_r2",
                    **pair[model],
                )
            )
    with (HERE / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    with (HERE / "comparison.json").open("x") as f:
        f.write(body + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-local",
        action="store_true",
        help="exclusively create comparison.csv and comparison.json",
    )
    args = parser.parse_args()
    result = compare()
    body = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.save_local:
        save(result, body)
    print(body)
