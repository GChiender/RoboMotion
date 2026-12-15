"""Rebuild the frozen experiment from local sealed sources. No subscribers or publishers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/"Tools/p30w_motion"), str(HERE.parent/"task_p30w_auto_actions")]
from prepare import packets, NAMES, STATE, TARGET
from command_events import SHAPES
from auto_turn_tail import measure_settled_tail
from validate_recoil_transfer import TRIALS

SESSIONS = ["步控_20261211T092739_087264209Z", "步控_20261212T020144_818778464Z",
            "步控_20261212T022002_376950376Z"]
MS = 1_000_000


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(paths, start=None, stop=None):
    rows = {key: [] for key in ("imu", "state", "target")}
    for n, (k, (stamp, _, mono, v)) in enumerate(packets(paths, start, stop, {}, Counter())):
        if k in rows:
            rows[k].append((stamp, mono, n, v))
    window = dict(joint_names=NAMES, target_fields=TARGET,
                  imu_fields="ax ay az wx wy wz qx qy qz qw".split())
    for k, records in rows.items():
        t, h, order, raw = map(np.asarray, zip(*records))
        if not (np.all(np.diff(t) > 0) and np.all(np.diff(h) >= 0)):
            raise ValueError(f"{k}: clock regression")
        prefix = "" if k == "state" else f"raw_{k}_"
        window[prefix+"send_ns"] = t
        window[prefix+"mono_ns"] = h
        window[k+"_order" if k == "state" else prefix+"order"] = order
        data = raw.reshape(len(t), *SHAPES[k])
        if k == "state":
            for j, field in enumerate(("q", "dq", "tau", *STATE[3:])):
                window[field] = data[:, :, j]
        else:
            window["raw_"+k] = data
    return window


def record(out, name, w, meta, files):
    path = out / (name+".npz")
    np.savez_compressed(path, **w)
    meta.update(sha256={str(p): sha(p) for p in files}, native_sha256=sha(path))
    (out/(name+".json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(name, meta["capture_id"], meta["anchors"], flush=True)


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    a, b, c = [root/name for name in SESSIONS]
    manifests = [read(s/"session.json") for s in (a,b,c)]
    if (len({m["capture_id"] for m in manifests}) != 3 or
        len({m["urdf_sha256"] for m in manifests}) != 1 or
        any(m["source_kind"] != "real" or m["device"] != "P30W-C0-HW0D3"
            or m["urdf_sha256"] != sha(Path(m["urdf"])) for m in manifests)):
        raise ValueError("capture or model identity mismatch")
    stamp = a/"第一组坐站对照/sealed_input/source.json"
    mapping = read(stamp)["raw"].values()
    paths = [a/"raw"/r["session_shard"] for r in mapping if "000069" <= r["session_shard"][:6] <= "000072"]
    if len(paths) != 4 or any(sha(a/"raw"/r["session_shard"]) != r["sha256"] for r in mapping):
        raise ValueError("changed source")
    clip = c/"姿态试验/命令行起身_20261212T040808Z_64cc06/起身全过程"
    index = read(clip/"manifest.json")
    if Path(index["session"]) != c or Path(index["telemetry_source"]) != c/"定向遥测实录":
        raise ValueError("wrong stand export")
    jobs = [("A", a, paths, [stamp]), ("B", b, [b/"raw/000001.jsonl.gz",b/"raw/000003.jsonl.gz"], []),
            ("C", c, [clip/"raw.jsonl.gz"], [clip/"manifest.json",clip/"缺口.jsonl"])]
    for (label, src, shards, aux), m in zip(jobs, manifests):
        for group in ([[p] for p in shards] if label == "B" else [shards]):
            w = decode(group)
            legs = [i for i,n in enumerate(NAMES) if not n.endswith("_foot_joint")]
            kp = w["raw_target"][:, legs, TARGET.index("stiffness")]
            ids = np.flatnonzero(np.all(kp[:-1]==0, axis=1) & np.all(kp[1:]==500, axis=1)) + 1
            if not len(ids):
                raise ValueError(f"{label}: missing stand edge")
            name = label if label != "B" else "B"+str(int(group[0].name[:6]))
            record(out, name, w, dict(kind="stand", session=label, capture_id=m["capture_id"],
                  urdf=m["urdf"], urdf_sha256=m["urdf_sha256"],anchors=w["raw_target_send_ns"][ids].tolist()),
                  [src/"session.json", *group, *aux])
    for action, uuid in TRIALS.items():
        trial = c/"自动补录"/action
        meta = read(trial/"trial.json")
        rate = meta["schedule"]["requested_turn_rate_rad_s"]
        if meta["run_uuid"] != uuid or rate != .18 or meta["urdf_sha256"] != manifests[2]["urdf_sha256"]:
            raise ValueError("unexpected turn")
        tail = measure_settled_tail(trial, meta, meta["target"]["relative_yaw_deg"])
        if tail["status"] != "observed":
            raise ValueError(tail)
        sources = [c/p for p in tail["source_files"]]
        raw = [p for p in sources if p.parent == c/meta["source"]/"raw"]
        first = int(raw[0].name[:6])
        before = [raw[0].with_name(f"{i:06d}.jsonl.gz") for i in (first-2,first-1)]
        w = decode(before+raw, meta["start_ns"]-100*MS, tail["window"]["host_deadline_ns"]+20*MS)
        record(out, action, w, dict(kind="turn", session="C", capture_id=meta["capture_id"],
               anchors=[tail["reference_board_ns"]], trial=meta, tail=tail, urdf=manifests[2]["urdf"],
               urdf_sha256=meta["urdf_sha256"]), [c/"session.json", c/meta["source"]/"session.json",
               trial/"trial.json",trial/"commands.jsonl", c/"markers.jsonl", *before, *sources])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("capture_root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.capture_root.resolve(), args.out)
