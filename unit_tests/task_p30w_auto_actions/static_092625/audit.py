"""Closed, local, read-only audit of the 09:26:25 P30W trial."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Tools/p30w_motion"))
import prepare as p

ROOT = (Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/静态只读_20261212T092625Z')
MS = 1000000
NS = 1000000000


class Window:
    """Same break and two-clock rule as 三路严格稳定监测/monitor.py."""
    def __init__(self, keys):
        self.keys = keys
        self.first = {}
        self.last = {}
        self.longest = 0
        self.bounds = None

    def add(self, key, board, host, gap, good):
        if key not in self.keys:
            return
        if gap or not good:
            self.finish()
            self.first.clear()
        self.last[key] = (board, host)
        if good:
            self.first.setdefault(key, self.last[key])

    def finish(self):
        duration = 0
        if len(self.first) == len(self.keys):
            bounds = [[max(self.first[k][i] for k in self.keys),
                       min(self.last[k][i] for k in self.keys)] for i in range(2)]
            duration = max(0, min(b - a for a, b in bounds))
            if duration > self.longest:
                self.longest = duration
                self.bounds = bounds
        return dict(longest_ns=self.longest, tail_ns=duration, board_host_bounds_ns=self.bounds,
                    has_60s=self.longest >= 60 * NS)


def stats(x):
    return dict(min=x.min(axis=0).tolist(), median=np.median(x,axis=0).tolist(),
                max=x.max(axis=0).tolist(), peak_abs=np.abs(x).max(axis=0).tolist(),
                range=np.ptp(x, axis=0).tolist())


def source(dual):
    if dual:
        return (ROOT.with_name("静态双摄_20261212T092827Z"),
                "f5e7ae85e03f4626ad52a6aa0368d212", HERE/"audit_092827.json")
    return ROOT, "28cc324d4da7414bbaf169f475d1733b", HERE/"audit.json"


def audit(root, identity):
    capture = json.loads((root/"capture.json").read_text())
    session = json.loads((root/"session.json").read_text())
    files = sorted((root/"raw").glob("*.jsonl.gz"))
    if (capture["state"] != "completed" or capture["closed_segments"] != len(files)
            or len(list((root/"raw").iterdir())) != len(files)
            or session["capture_id"] != identity):
        raise ValueError("Unexpected or incomplete capture")
    outages = p.intervals(p.session_events(root, False))
    if outages or capture["queue_loss_by_topic"]:
        raise ValueError(("Event interruptions require explicit splitting", outages))
    streams = {k:[] for k in p.TOPICS.values()}
    raw = Counter()
    windows = {"three": Window(["imu", "state", "target"]), "four": Window(list(streams))}
    events = []
    old = None
    max_same = 0
    invalid = Counter()
    for n, (k, (b, wall, h, x)) in enumerate(p.packets(files, None, None, {}, raw)):
        good = bool(np.isfinite(x).all())
        if k == "imu":
            if x[:6] != old:
                old, since = x[:6], b
            max_same = max(max_same, b - since)
            good = good and b - since < 100 * MS
        if k == "state":
            good = good and all(j[5] == 4096 and j[6] == 0 for j in x)
        rows = streams[k]
        db = dh = 0
        cause = []
        if rows:
            db, dh = b - rows[-1][0], h - rows[-1][2]
            if not 0 < db <= p.DEVICE_LIMIT_MS[k] * MS:
                cause.append("board")
            if not 0 <= dh <= p.HOST_LIMIT_MS[k] * MS:
                cause.append("host")
        if not good:
            invalid[k] += 1
            cause.append("invalid_or_frozen")
        if cause:
            events.append(dict(global_frame=n+1, key=k, stream_frame=len(rows)+1,
                               board_ns=b, host_ns=h, offset_s=(h-capture["start_mono_ns"])/NS,
                               cause=cause, board_ms=db/MS, host_ms=dh/MS))
        for w in windows.values():
            w.add(k, b, h, bool(cause), good)
        rows.append((b,wall,h,n,x))
    if raw != capture["frames"]:
        raise ValueError((raw, capture["frames"]))
    out = dict(input=str(root), capture_id=session["capture_id"], metadata=capture,
               sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
               group_sample=(json.loads((root/"运动组只读.json").read_text())
                             if (root/"运动组只读.json").is_file() else None),
               outages=outages, breaks=events, streams={}, max_imu_repeated_ms=max_same/MS,
               windows={k:w.finish() for k,w in windows.items()})
    t, data = {}, {}
    for k, rows in streams.items():
        t[k], data[k] = p.unpack(rows, k)
        ts = t[k]
        diff = np.diff(ts[:,[0,2]],axis=0)/MS
        out["streams"][k] = dict(frames=len(rows), invalid=invalid[k],
            hz=(len(rows)-1)*NS/(int(ts[-1,0])-int(ts[0,0])),
            board_host_limits_ms=[p.DEVICE_LIMIT_MS[k], p.HOST_LIMIT_MS[k]],
            max_board_host_ms=diff.max(axis=0).tolist(), min_board_host_ms=diff.min(axis=0).tolist(),
            gaps=sum(e["key"]==k for e in events))
    valid = np.ones(len(t["state"]),dtype=bool)
    for k in ("imu","target","cmd"):
        _, age, ok = p.align(t["state"],t[k],p.DEVICE_LIMIT_MS[k]*MS)
        valid &= ok
        out["streams"][k]["causal_unmatched_at_state"] = int((~ok).sum())
    out["all_causal_at_state"] = int(valid.sum())
    imu, state, target, cmd = (data[k] for k in ("imu", "state", "target", "cmd"))
    out["cmd"] = dict(nonzero_frames=int(np.any(cmd!=0,axis=1).sum()), xyz=stats(cmd))
    norm = np.linalg.norm(imu[:,6:],axis=1)
    x,y,z,w = (imu[:,6:]/norm[:,None]).T
    rpy = np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                    np.arcsin(np.clip(2*(w*y-z*x),-1.,1.)),
                    np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))]).T
    out["imu"] = dict(quat_norm=stats(norm), gyro_rad_s=stats(imu[:,3:6]),
                      acc_norm=stats(np.linalg.norm(imu[:,:3],axis=1)),
                      rpy_deg=stats(np.degrees(rpy)))
    out["feedback"] = dict(status=np.unique(state[:,:,5]).tolist(),
                           err=np.unique(state[:,:,6]).tolist(), names=p.NAMES,
                           q_rad=stats(state[:,:,0]), dq_rad_s=stats(state[:,:,1]),
                           wheel_names=p.NAMES[3::4], wheel_dq_rad_s=stats(state[:,3::4,1]),
                           wheel_q_rad=stats(state[:,3::4,0]))
    heart = target[:,:,6]
    out["mit"] = dict(heart_inconsistent=int((np.ptp(heart,axis=1)!=0).sum()),
                      heart_step_bad=int((np.diff(heart[:,0])%200!=1).sum()),
                      wheel_dq_rad_s=stats(target[:,3::4,1]), q_rad=stats(target[:,:,0]),
                      gains_cap=np.unique(target[:,:,3:6].reshape(-1,3),axis=0).tolist())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Create a new audit file. Never replace it.")
    ap.add_argument("--dual", action="store_true", help="Audit telemetry for 09:28:27 instead.")
    args = ap.parse_args()
    root, identity, path = source(args.dual)
    result = audit(root, identity)
    if args.write:
        with path.open("x") as f:
            json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    elif result != json.loads(path.read_text()):
        raise RuntimeError("Recomputed audit differs")
    for key in ("windows", "streams", "max_imu_repeated_ms", "cmd", "imu"):
        print(key, result[key])
    print(result["feedback"]["wheel_dq_rad_s"])
    print(result["mit"]["heart_step_bad"],result["mit"]["gains_cap"][:8])
    print("breaks",len(result["breaks"]),result["breaks"][:3])
