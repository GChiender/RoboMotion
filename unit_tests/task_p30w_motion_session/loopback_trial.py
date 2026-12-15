"""Publish old P30W bytes to an isolated localhost router and exercise the actual operator CLI."""
import gzip
import json
import os
import signal
import socket
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import zenoh

PROJECT=(Path.home() / 'Workspace/RoboDog')
ENTRY=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
OUT.mkdir(exist_ok=False)
SESSION=OUT/'loopback_capture'
SOURCE=PROJECT/'实验/P30W_自动入库_20261210T070552Z/telemetry/000001/telemetry.jsonl.gz'
TOPICS={'latentos/imu','latentos/joint_state','latentos/joint_command_mit','latentos/mc/se2_velocity_command'}
rows=[]
with gzip.open(SOURCE,'rt') as stream:
    for line in stream:
        _,mono,topic,payload=json.loads(line)
        if topic in TOPICS:
            rows.append((mono,topic,bytes.fromhex(payload)))
        if rows and mono-rows[0][0]>7_200_000_000:
            break
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
ep=f'127.0.0.1:{port}'
cfg=zenoh.Config.from_json5(json.dumps({'mode':'router','listen':{'endpoints':['tcp/'+ep]},
    'scouting':{'multicast':{'enabled':False},'gossip':{'enabled':False}},
    'transport':{'shared_memory':{'enabled':False}}}))
notes={}
with zenoh.open(cfg) as router, (OUT/'operator.log').open('w') as log:
    child=subprocess.Popen([str(ENTRY),'record',str(SESSION),'--endpoint',ep],stdout=log,stderr=log)
    try:
        for i in range(150):
            if child.poll() is not None: raise RuntimeError('recorder stopped, see operator.log')
            if (SESSION/'events.jsonl').is_file() and 'transport_up' in (SESSION/'events.jsonl').read_text():break
            time.sleep(.05)
        else:raise RuntimeError('missing Zenoh subscription')
        # Exercise the same start/end commands that the operator runs before/after a motion.
        start=time.monotonic()
        active=False
        for mono,topic,payload in rows:
            elapsed=(mono-rows[0][0])/1e9
            if elapsed>6.4:break
            wait=start+elapsed-time.monotonic()
            if wait>0:time.sleep(wait)
            if not active and 'start' not in notes and elapsed>=1:
                status=json.loads((SESSION/'capture.json').read_text())
                if status['ready']:
                    subprocess.run([str(ENTRY),'mark',str(SESSION),'start','回环动作'],check=True,stdout=log,stderr=log)
                    notes['start']=elapsed
                    active=True
            if active and elapsed>=5.8:
                subprocess.run([str(ENTRY),'mark',str(SESSION),'end','回环动作'],check=True,stdout=log,stderr=log)
                notes['end']=elapsed
                active=False
            # Simulate loss of observation without moving a robot.
            if 2.5<=elapsed<3.3:continue
            router.put(topic,payload)
        assert notes.keys()=={'start','end'}
        child.send_signal(signal.SIGINT)
        result=child.wait(timeout=90)
        assert result==0, (result,'see operator.log')
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=90)
action=SESSION/'analysis/回环动作'
meta=json.loads((action/'action.json').read_text())
s=json.loads((action/'data/summary.json').read_text())
v=json.loads((action/'urdf/summary.json').read_text())
markers=list(map(json.loads,(SESSION/'markers.jsonl').read_text().splitlines()))
assert meta['start_mono_ns']==markers[0]['host_mono_ns'] and meta['end_mono_ns']==markers[1]['host_mono_ns']
assert v['paired_rows']>100 and v['sequences']>=2 and v['rows']==s['joint_frames']
assert any(g in s['gaps'] for g in ('host_receive_gap','device_publish_gap'))
counts={}
with gzip.open(SOURCE,'rt') as stream:
    # Compare byte provenance by topic and original payload for every ingested callback.
    origins={(r[2],r[3]) for line in stream if (r:=json.loads(line))[2] in TOPICS}
for path in sorted((SESSION/'raw').glob('*.jsonl.gz')):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            t,m,topic,hexdata=json.loads(line)
            assert (topic,hexdata) in origins
            counts[topic]=counts.get(topic,0)+1
assert set(counts)==TOPICS
for path in (action/'data/segments').glob('*.npz'):
    with np.load(path,allow_pickle=False) as f:
        assert np.all((f['mono_ns']>=meta['start_mono_ns']) & (f['mono_ns']<meta['end_mono_ns']))
        assert f['q'].shape[1:]==(16,) and f['target'].shape[1:]==(16,7) and f['imu'].shape[1:]==(10,)
assert meta['capture_urdf_sha256']==meta['replay_urdf_sha256']==v['urdf_sha256']
result=dict(validation='local loopback with archived real P30W payloads and simulated 0.8 s gap',raw_frames=counts,
            action_window_seconds=(meta['end_mono_ns']-meta['start_mono_ns'])/1e9,
            feedback=v['rows'],paired=v['paired_rows'],sequences=v['sequences'],gap_types=s['gaps'],
            model=v['urdf_sha256'])
(OUT/'verified.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(result)
