"""Closed 09:59:12 recording only. Offline readback with no transport or controller."""
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=(Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/三圈前检_20261212T095912Z')
IDENTITY="cdb94f3bd35548e8bbbf988ba83199f8"
AUDITOR=HERE.parent/"static_092625/audit.py"
spec=importlib.util.spec_from_file_location("static_092625_audit",AUDITOR)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
TOPIC="latentos/mc/se2_velocity_command"
NS=base.NS


def require(test,why):
    if not test:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CommandProof:
    def __init__(self):
        self.count=0
        self.hits=0
        self.axes=[0]*3
        self.maxima=[0.]*3
        self.first=self.last=None

    def add(self,shard,line,board,host,xyw):
        require(len(xyw)==3 and all(map(math.isfinite,xyw)),"nonfinite command")
        self.count+=1
        for i,v in enumerate(xyw):
            self.axes[i]+=int(v!=0)
            self.maxima[i]=max(abs(v),self.maxima[i])
        if any(v!=0 for v in xyw):
            self.hits+=1
            self.last=dict(shard=shard,line=line,board_ns=board,host_ns=host,xyw=list(xyw))
            if self.first is None:
                self.first=self.last

    def finish(self):
        return dict(packets=self.count,nonzero_packets=self.hits,per_axis_nonzero=self.axes,
                    max_abs=self.maxima,first_nonzero=self.first,last_nonzero=self.last)


def read_commands():
    proof=CommandProof()
    codec=base.p.TYPES[TOPIC]
    for f in sorted((ROOT/"raw").glob("*.jsonl.gz")):
        with gzip.open(f,"rb") as rows:
            for n,row in enumerate(rows,1):
                if TOPIC.encode() not in row:
                    continue
                wall,host,topic,payload=json.loads(row)
                require(topic==TOPIC,"topic mismatch")
                payload=io.BytesIO(bytes.fromhex(payload))
                z=codec.decode(payload)
                require(z.schema_version==z.SCHEMA_VERSION and z.send_time_ns>0
                        and not payload.read(1),"SE2 decode")
                proof.add(int(f.name.split(".")[0]),n,z.send_time_ns,host,(z.x,z.y,z.yaw))
    return proof.finish()


def summarize_window(w,start):
    duration=w["longest_ns"]
    bounds=w["board_host_bounds_ns"]
    require((duration>=60*NS)==w["has_60s"],"inconsistent 60s gate")
    offsets=None
    if bounds:
        require(duration==min(b-a for a,b in bounds),"clock duration")
        offsets=[(x-start)/NS for x in bounds[1]]
    else:
        require(duration==0,"missing interval")
    return dict(longest_s=duration/NS,tail_s=w["tail_ns"]/NS,has_60s=w["has_60s"],
                host_offsets_s=offsets)


def run():
    identity=json.loads((ROOT/"session.json").read_bytes())
    require(identity['capture_id']==IDENTITY and identity["source_kind"]=="real"
            and identity["device"]=="P30W-C0-HW0D3" and identity["capture_only"],"session identity")
    ref=HERE.parents[2]/"Tools/p30w_motion/auto_capture_templates/三路严格稳定监测/monitor.py"
    monitor=ROOT/"三路严格稳定监测/monitor.py"
    require(digest(monitor)==digest(ref),"recorded monitor differs")
    data=base.audit(ROOT,IDENTITY)
    commands=read_commands()
    require(commands["packets"]==data["streams"]["cmd"]["frames"] and
            commands["nonzero_packets"]==data["cmd"]["nonzero_frames"] and
            commands["max_abs"]==data["cmd"]["xyz"]["peak_abs"],"raw SE2 reread differs")
    cap=data["metadata"]
    start=cap["start_mono_ns"]
    stats={}
    for name,v in data["streams"].items():
        issues=[e for e in data["breaks"] if e["key"]==name]
        stats[name]=dict(v,board_breaks=sum("board" in e["cause"] for e in issues),
                          host_breaks=sum("host" in e["cause"] for e in issues))
    summary=dict(duration_s=(cap["stop_mono_ns"]-start)/NS,reason=cap["reason"],
                 shards=len(data["sha256"]),streams=stats,
                 windows={k:summarize_window(v,start) for k,v in data["windows"].items()},
                 se2_readback=commands,
                 max_imu_repeated_ms=data["max_imu_repeated_ms"],
                 status=data["feedback"]["status"],errors=data["feedback"]["err"],
                 group=data["group_sample"],mit_heart_mismatch=data["mit"]["heart_inconsistent"],
                 mit_heart_skips=data["mit"]["heart_step_bad"],
                 wheel_velocity_peak_abs=data["feedback"]["wheel_dq_rad_s"]["peak_abs"],
                 mit_wheel_velocity_peak_abs=data["mit"]["wheel_dq_rad_s"]["peak_abs"],
                 rpy_range_deg=data["imu"]["rpy_deg"]["range"],all_causal_at_state=data["all_causal_at_state"])
    data["summary"]=summary
    data["evidence_sha256"]={str(p):digest(p) for p in (AUDITOR,Path(base.p.__file__),monitor,
                                ROOT/"session.json",ROOT/"capture.json",ROOT/"events.jsonl",ROOT/"tunnel.jsonl")}
    return data


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=run()
    dest=HERE/"result.json"
    if args.write:
        with dest.open("x") as f:
            json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    else:
        require(json.loads(dest.read_bytes())==result,"different results")
    print(json.dumps(result["summary"],ensure_ascii=False,indent=2))
