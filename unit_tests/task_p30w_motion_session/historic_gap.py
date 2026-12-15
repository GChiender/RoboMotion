"""Check a real prior SSH dropout with identical original bytes and host/device timestamps."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

root=(Path.home() / 'Workspace/RoboDog')
old=root/'实验/P30W_can3_相机_20261210T055907Z/重连验收/telemetry'
session=Path(sys.argv[2])/'historic_reconnect'
raw=session/'raw'
raw.mkdir(parents=True)
topics={'latentos/imu','latentos/joint_state','latentos/joint_command_mit','latentos/mc/se2_velocity_command'}
imus=[]
for idx,src in enumerate(sorted(old.glob('*/telemetry.jsonl.gz')),1):
    with gzip.open(src,'rb') as original, gzip.open(raw/f'{idx:06}.jsonl.gz','xb',compresslevel=1) as dest:
        for line in original:
            wall,mono,k,h=json.loads(line)
            if k in topics:
                dest.write(line)
            if k=='latentos/imu':
                imus.append(mono)
dt=np.diff(imus)
idx=int(dt.argmax())
a,b=imus[idx:idx+2]
with (session/'markers.jsonl').open('x') as f:
    for event,mono in [('start',a-1_500_000_000),('end',b+2_000_000_000)]:
        print(json.dumps(dict(name='历史断流窗口',event=event,host_mono_ns=mono),ensure_ascii=False),file=f)
subprocess.run([sys.argv[1],'compare',str(session),'--action','历史断流窗口'],check=True)
out=session/'analysis/历史断流窗口'
series=json.loads((out/'urdf/summary.json').read_text())
gaps=list(map(json.loads,(out/'data/gaps.jsonl').read_text().splitlines()))
assert any(x['kind']=='host_receive_gap' and x['stream']=='imu' and x['start_mono_ns']==a and x['end_mono_ns']==b for x in gaps)
assert 3.0<(b-a)/1e9<3.02 and series['sequences']>=2 and series['paired_rows']>100
ids={}
for f in sorted((out/'urdf/segments').glob('*.npz')):
    with np.load(f) as z:
        for seq in np.unique(z['sequence_id']):
            m=z['mono_ns'][z['sequence_id']==seq]
            ids.setdefault(int(seq),[]).extend([int(m.min()),int(m.max())])
assert all(not (min(xs)<=a and max(xs)>=b) for xs in ids.values())
print(json.dumps(dict(imu_callback_gap_s=(b-a)/1e9,rows=series['rows'],matched=series['paired_rows'],runs=len(ids)),ensure_ascii=False))
