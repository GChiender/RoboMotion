"""Exercise the installed field recorder with synthetic SDK messages over local Zenoh only."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import zenoh

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MOTION = PROJECT / "Tools/p30w_motion"
sys.path.insert(0,str(MOTION / "tests"))
from test_command_cli import ACTUATED, raw_fixture


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text())


def replay(folder, name, *, outage=None, profile=None):
    fixture = folder / (name + "-source")
    raw_fixture(fixture, outage=outage)
    rows=[]
    for path in sorted((fixture/"raw").glob("*.gz")):
        with gzip.open(path,"rt") as f:
            rows.extend(json.loads(line) for line in f)
    target = folder / name
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        ep = f"127.0.0.1:{sock.getsockname()[1]}"
    cfg=zenoh.Config.from_json5(json.dumps({"mode":"router","listen":{"endpoints":["tcp/"+ep]},
        "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}},
        "transport":{"shared_memory":{"enabled":False}}}))
    cmd=[str(MOTION/"motion"),"record",str(target),"--endpoint",ep,"--pre-ms","200","--post-ms","180"]
    if profile:
        cmd += ["--profile",str(profile)]
    with zenoh.open(cfg) as router, (folder/(name+".log")).open("w") as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+12
            while time.monotonic()<deadline:
                if child.poll() is not None: raise RuntimeError("capture exited before subscription")
                if (target/"events.jsonl").is_file() and '"transport_up"' in (target/"events.jsonl").read_text():
                    break
                time.sleep(.02)
            else:
                raise RuntimeError("missing loopback subscription")
            start = time.monotonic_ns()+30_000_000
            for _,mono,topic,payload in rows:
                delay = (start+mono-rows[0][1]-time.monotonic_ns())/1e9
                if delay > 0:
                    time.sleep(delay)
                router.put(topic, bytes.fromhex(payload))
            # Stop while the publisher is still considered live by the 100 ms quiet timer.
            time.sleep(.006)
            child.send_signal(signal.SIGINT)
            code=child.wait(timeout=120)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                child.wait(timeout=120)
    if code:
        raise RuntimeError(f"captured session exit={code}, see {name}.log")
    out=target/"calibration"
    assert len(table(out/"现场逐轴.csv"))==16
    assert (out/"现场报告.md").is_file() and (out/"profiles.json").is_file()
    assert (out/"refined/report.json").is_file() and (out/"不可测边沿.csv").is_file()
    lines=[json.loads(s) for s in (out/"断流.jsonl").read_text().splitlines()]
    assert len(table(out/"releases.csv"))==1
    event=table(out/"releases.csv")[0]
    assert event["joint"]==ACTUATED
    if outage:
        assert event["real_status"] != "estimated" and event["real_delay_ms"]=="", event
        assert table(out/"不可测边沿.csv") and any("device_publish_gap" in json.dumps(line) for line in lines)
    else:
        assert not table(out/"不可测边沿.csv") and len(table(out/"未配对边沿.csv"))==1
        assert event["real_status"]=="estimated" and float(event["real_delay_ms"])==24
        assert [float(event["real_lower_ms"]),float(event["real_upper_ms"])]==[22,24]
    if profile:
        assert (target/"frozen-input.json").read_bytes()==profile.read_bytes()
        assert read(target/"session.json")["frozen_input_sha256"]==hashlib.sha256(profile.read_bytes()).hexdigest()
        assert (out/"profiles.json").read_bytes()==profile.read_bytes()
    return {"session":name,"exit":code,"real_status":event["real_status"],"real_delay_ms":event["real_delay_ms"],
            "gap_records":len(lines),"frozen":bool(profile),"rows":16}


def main(root):
    root.mkdir(exist_ok=False,parents=True)
    clean=replay(root,"known-24ms")
    profile=root/"known-24ms/calibration/profiles.json"
    lost=replay(root,"lost-edge",outage=(414,460),profile=profile)
    zero=root/"zero-packets"
    with (root/"zero.log").open("w") as log:
        proc=subprocess.run([str(MOTION/"motion"),"record",str(zero),"--endpoint","127.0.0.1:1",
                             "--seconds","1","--profile",str(profile)],stdout=log,stderr=subprocess.STDOUT,timeout=25)
    zr=zero/"calibration"
    assert proc.returncode==2 and read(zr/"report.json")["status"]=="no_holdout_data"
    assert len(table(zr/"现场逐轴.csv"))==16 and "no_packets" in (zr/"断流.jsonl").read_text()
    assert (zr/"profiles.json").read_bytes()==profile.read_bytes()
    status=dict(clean=clean,broken=lost,empty=dict(exit=proc.returncode,rows=16,status="no_packets"))
    (root/"result.json").write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n")
    print(status)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
