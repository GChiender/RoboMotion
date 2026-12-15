"""Offline validation of the installed operator entry. All generated samples stay on loopback."""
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

import numpy as np
import zenoh

project = (Path.home() / 'Workspace/RoboDog')
motion = project / "Tools/p30w_motion"
sys.path.insert(0, str(motion/"tests"))
from test_command_cli import raw_fixture, ACTUATED
root = Path(sys.argv[1]).resolve()
root.mkdir(exist_ok=False)
result = {}
def call(*args):
    with (root/"offline-commands.log").open("a") as log:
        proc = subprocess.run([str(motion/"motion"), *map(str,args)], stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} {args[1]}, rc={proc.returncode}; see {log.name}")
def read(p):return json.loads(p.read_text())
def packet_rows(paths):
    for path in paths:
        with gzip.open(path, "rt") as f:
            for line in f:
                yield json.loads(line)
def check_positive(session):
    out = session/"command_events"
    report = read(out/"summary.json")
    assert report["event_count"]==1 and report["simulation_counts"]=={"compared":1},report
    event = out/"events"/"000001"
    with (out/"latency.csv").open() as f:
        rows = list(csv.DictReader(f))
    real = next(r for r in rows if r["joint"]==ACTUATED)
    assert real["real_status"]=="estimated" and float(real["real_first_sample_ms"])==24.,real
    assert float(real["real_lower_ms"])==22. and float(real["real_upper_ms"])==24.,real
    assert (event/"dynamics/sim.npz").is_file()
    metrics = read(event/"dynamics/metrics.json")
    assert len(metrics["by_joint"])==16,metrics.keys()
    with np.load(event/"window.npz", allow_pickle=False) as w:
        assert w["q"].shape[1]==16 and w["raw_imu"].shape[1]==10
        assert w["send_ns"][0] < int(real["command_ns"]) < w["send_ns"][-1]
    raw = {(r[2],r[3]) for r in packet_rows(sorted((session/"raw").glob("*.gz")))}
    saved = {(r[2],r[3]) for r in packet_rows(sorted((out/"raw").glob("*.gz")))}
    assert saved and saved<=raw, (len(raw),len(saved))
    return {"report":report,"wheel_response":real,"raw_unique_topic_payload_pairs":len(saved),
            "metrics":metrics["aggregate"]}
# Direct closed-session replay. Fingerprinted, original heartbeat-only data is the negative control.
history=root/"real_constant"
(history/"raw").mkdir(parents=True)
source=project/"实验/P30W_自动入库_20261210T070552Z/telemetry/000002/telemetry.jsonl.gz"
(history/"raw/000001.jsonl.gz").symlink_to(source)
call("compare",history,"--command-events")
neg=read(history/"command_events/summary.json")
assert neg["event_count"]==0 and neg["status"]=="no_changes"
result["historical_unchanged"]={"source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"result":neg}
clean=root/"known-24ms"
raw_fixture(clean)
options=["--pre-ms","200","--post-ms","180"]
call("compare",clean,"--command-events",*options)
result["known_delay"]=check_positive(clean)
# Keep the same edge and mask its real response across a dropout.
lost = root/"lost-response"
raw_fixture(lost,outage=(414,460))
call("compare",lost,"--command-events",*options)
out=lost/"command_events"
assert list(open(out/"gaps.jsonl"))
neg=read(out/"summary.json")
assert neg["event_count"]==1 and not neg["response_counts"].get("estimated") and not neg["simulation_counts"].get("compared"),neg
result["outage_over_response"]=neg
# Test record -> automatic detection without manual markers.
rx = root/"zenoh-capture"
rows=list(packet_rows(sorted((clean/"raw").glob("*.gz"))))
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
ep=f"127.0.0.1:{port}"
cfg=zenoh.Config.from_json5(json.dumps({"mode":"router","listen":{"endpoints":["tcp/"+ep]},
    "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}},"transport":{"shared_memory":{"enabled":False}}}))
with zenoh.open(cfg) as router, (root/"operator.log").open("w") as log:
    child=subprocess.Popen([str(motion/"motion"),"record",str(rx),"--endpoint",ep,*options],stdout=log,stderr=subprocess.STDOUT)
    try:
        stop=time.monotonic()+10
        while time.monotonic()<stop:
            if child.poll() is not None: raise RuntimeError("operator CLI exited early")
            if (rx/"events.jsonl").exists() and "transport_up" in (rx/"events.jsonl").read_text(): break
            time.sleep(.025)
        else: raise RuntimeError("missing subscription")
        t0=time.monotonic_ns()+20_000_000
        for _,mono,topic,payload in rows:
            left=(t0+mono-rows[0][1]-time.monotonic_ns())/1e9
            if left>0:time.sleep(left)
            router.put(topic, bytes.fromhex(payload))
        time.sleep(.02)
        child.send_signal(signal.SIGINT)
        assert child.wait(timeout=90)==0,"see operator.log"
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=90)
result["read_only_recorder_loopback"]=check_positive(rx)
(root/"acceptance.json").write_text(json.dumps(result,allow_nan=False,indent=2,ensure_ascii=False)+"\n")
print("original real constant, known 24 ms, interrupted response and full operator loopback passed")
