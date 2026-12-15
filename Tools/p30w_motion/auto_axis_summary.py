"""Read-only summary of one P30W session. No controller, transport or replay."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from auto_action_drive import AXIS_ACTIONS, LEFT_CHECK_TICKS
from auto_axis_evidence import axis_evidence


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(65536), b""):
            sha.update(block)
    return sha.hexdigest()


def observed(rows):
    groups = {key: defaultdict(set) for key in ("左横移", "右横移", "前进", "后退")}
    for row in rows:
        if (row.get("action") in LEFT_CHECK_TICKS or row["status"] != "exported"
                or row["tail_100ms"] not in ("walk", "stand")):
            continue
        x, y = row["x"], row["y"]
        direction = "左横移" if y > 0 else "右横移" if y < 0 else "前进" if x > 0 else "后退"
        groups[direction][abs(y or x)].add(row["tail_100ms"])
    result = {}
    for name, bins in groups.items():
        walk = [k for k, states in bins.items() if states == {"walk"}]
        stand = [k for k, states in bins.items() if states == {"stand"}]
        result[name] = dict(
            lowest_walk=min(walk, default=None), highest_walk=max(walk, default=None),
            highest_stand=max(stand, default=None),
            conflicts=sorted(k for k, states in bins.items() if len(states) > 1),
            nonmonotonic=bool(walk and stand and min(walk) < max(stand)),
        )
    return result


def _row(path, capture_id):
    info = json.loads((path / "trial.json").read_bytes())
    action = info["action"]
    if (info["capture_id"] != capture_id or info["name"] != path.name
            or action not in AXIS_ACTIONS or not path.name.startswith(action + "_")):
        raise ValueError("试次身份不符")
    x, y, _ = AXIS_ACTIONS[action]
    data = path / "data"
    item = dict(name=path.name, action=action, x=x, y=y, status="pending", tail_100ms="unknown")
    if not (data / "export.json").is_file():
        item["execution"] = info.get("execution_status")
        return item
    report = json.loads((data / "export.json").read_bytes())
    if any(report[k] != info[k] for k in ("run_uuid", "name", "capture_id", "start_ns", "end_ns", "execution_status")):
        raise ValueError("导出与试次身份不符")
    check = axis_evidence(data / "arbitrated_se2.jsonl.gz", path / "commands.jsonl", info)
    if check != report["axis_check"] or digest(path / "commands.jsonl") != report["sent"]["sha256"]:
        raise ValueError("指令日志或仲裁证据已变更")
    item.update(status="incomplete", issues=report["move_evidence"]["issues"],
                cross_axis_count=check["cross_axis_count"], final_zero=check["final_zero_observed"])
    if "longitudinal_x" in check:
        item["longitudinal_x"] = check["longitudinal_x"]
    if (report["status"] != "exported" or item["issues"] or check["issues"]
            or report["telemetry_status"] != "exported"):
        return item
    if digest(data / "raw.jsonl.gz") != report["axis_raw_sha256"]:
        raise ValueError("遥测原包已变更")
    from auto_axis_response import axis_response
    result = axis_response(data / "raw.jsonl.gz", data / "arbitrated_se2.jsonl.gz", info)
    if result != report["axis_response"]:
        raise ValueError("原包复算不一致")
    item.update(status="exported", response_status=result["status"], issues=result["issues"])
    if result["status"] == "available":
        for key in ("tail_100ms", "walk_delay_ms", "wheel_peak_abs_rad_s"):
            item[key] = result[key]
    return item


def summarize(directory):
    session = Path(directory).expanduser().resolve(strict=True)
    meta = json.loads((session / "session.json").read_bytes())
    if meta["device"] != "P30W-C0-HW0D3" or not meta["capture_id"]:
        raise ValueError("未识别的 P30W 场次")
    rows = []
    for path in sorted((session / "自动补录").glob("*_*")):
        if not path.is_dir() or path.name.rsplit("_",1)[0] not in AXIS_ACTIONS:
            continue
        try:
            rows.append(_row(path, meta["capture_id"]))
        except (OSError, TypeError, ValueError, KeyError, EOFError) as exc:
            rows.append(dict(name=path.name, status="invalid", reason=str(exc)))
    return dict(session=str(session), trials=rows, observed=observed(rows),
                metric="各方向 SDK 目标绝对值。只统计末 100 ms 的 MIT 模式，同档冲突单列。"
                       "空值代表未测得。各档范围不能用于判定实测地速或安全限速。",
                physical_speed_verified=False)
