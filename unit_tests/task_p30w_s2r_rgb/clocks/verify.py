"""Compare delivered causal records against independent source queries."""
from pathlib import Path
import numpy as np
import sys,json,runpy,gzip,io,collections,hashlib,datetime
from concurrent.futures import ProcessPoolExecutor
w=(Path.home() / 'Workspace/RoboDog')
o=Path(sys.argv[1])
d=runpy.run_path(str(w/'Tools/p30w_motion/prepare.py'))
meta=json.loads((o/'summary.json').read_text())
s=w/'实验/P30W_运动采集'/meta['session']
sess=json.loads((s/'session.json').read_text())
assert all(sess[k]==meta[k] for k in ('device','urdf_sha256','capture_id'))
for f,h in meta['outputs'].items():assert hashlib.sha256((o/f).read_bytes()).hexdigest()==h
source=meta['source_sha256']
for f,h in source.items():assert hashlib.sha256((w/f).read_bytes()).hexdigest()==h
batches=list(map(json.loads,(o/'pairs.jsonl').read_text().splitlines()))
frames=[r for b in batches for r in b['frames']]
flat=dict(np.load(o/'telemetry.npz'))
required=collections.defaultdict(dict)
for i,f in enumerate(frames):
    assert i==f['row']
    for k in ('imu','state','target'):
        if f[k+'_status']=='ok':
            n,l=f[k+'_src']
            required[n][l]=(i,k)
            assert f[k+'_host_ns']<=f['host_ns'] and 0<=f['board_ns']-f[k+'_ns']<=(10 if k=='imu' else 4)*10**6
            assert f[k+'_ns']==flat[k+'_ns'][i] and flat[k+'_valid'][i]
        else:assert np.isnan(flat[k][i]).all() and not flat[k+'_valid'][i]
def verify(p):
    seen=0
    n=int(p.name.split('.')[0])
    imu=[]
    with gzip.open(p,'rb') as lines:
        for l,buf in enumerate(lines,1):
            if b'"latentos/imu"' not in buf[:80] and l not in required[n]:continue
            _,h,topic,hexstr=json.loads(buf)
            msg=d['TYPES'][topic].decode(bytes.fromhex(hexstr))
            stamp=msg.send_time_ns
            k=d['TOPICS'][topic]
            if k=='imu':
                key=tuple(getattr(getattr(msg,field),axis) for field in ('acceleration','angular_velocity') for axis in 'xyz')
                imu.append((stamp,h,key))
            if l not in required[n]:continue
            i,sensor=required[n][l]
            assert k==sensor and stamp==flat[k+'_ns'][i] and h==frames[i][k+'_host_ns']
            if k=='imu':v=(*key,*(getattr(msg.quaternion,a) for a in 'xyzw'))
            else:
                idx=[msg.joint_name.index(x) for x in flat['joint_names']]
                v=[[getattr(msg,x)[j] for x in flat[k+'_fields']]for j in idx]
            np.testing.assert_array_equal(np.asarray(v),flat[k][i])
            seen+=1
    assert seen==len(required[n])
    return seen,imu
raw=sorted(w/f for f in source if '/raw/' in f)
with ProcessPoolExecutor(6) as pool:results=list(pool.map(verify,raw))
records=[item for _,seq in results for item in seq]
previous=None;longest=0;count=0
for stamp,t,data in records:
    if previous is None or stamp-last>10_000_000 or data!=previous:start=stamp
    longest=max(longest,stamp-start);count+=int(stamp-start>=100_000_000)
    previous=data;last=stamp
assert all(b[0]>a[0] for a,b in zip(records,records[1:]))
assert count==0
breaks=collections.Counter()
prev={}
for i,f in enumerate(frames):
    a=prev.get(f['camera'])
    if f['break_before']:
        if a is None:kind='first'
        elif a['boot']!=f['boot']:kind='boot'
        elif a['segment']==f['segment'] and f['idx']>a['idx']+1 or f['segment']>a['segment'] and f['segment']<219:kind='schedule'
        else:kind='native'
        breaks[f['camera']+'_'+kind]+=1
    prev[f['camera']]=f
assert np.all(flat['state'][flat['state_valid'],:,6]==0)
state_bad=np.any(flat['state'][:,:,5]!=4096,axis=1)&flat['state_valid']
strict=lambda f:all(f[k+'_status']=='ok' and not f[k+'_host_jitter'] for k in ['imu','state','target'])
print(dict(segments=len(raw),checked=sum(r[0] for r in results),raw_imu=len(records),max_identical_ms=longest/1e6,freeze=count,bad_state=np.flatnonzero(state_bad).tolist(),breaks=dict(breaks),strict_frames=sum(map(strict,frames)),strict_pairs=sum(b['paired'] and all(map(strict,b['frames'])) for b in batches)))
print('utc',datetime.datetime.now(datetime.timezone.utc))
