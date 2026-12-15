"""Read only sealed shards 3–6 of the second connection of historical capture B."""
import json,gzip
import numpy as np
from s2r_transfer.sessions import BASE,SOURCES,URDF,SHA,NAMES,decode,require,match,sha,TOPICS
from s2r_station.timing_math import pulses
from s2r_unified.periodic_input import source
B=BASE/'P30W_运动采集'/SOURCES['B'][0]
PINS={B/'session.json':SOURCES['B'][2][0],**{B/'raw'/f'{i:06d}.jsonl.gz':s for i,s in enumerate((
    '6e5cebc9ff18d1325afac60a01f27474a5e27b818f9ee66d63b39aa51fc9904a',
    'fbe1ba824840340568da5c101dd4bf2b9d70dc93ec047724089721b3e4a67acd',
    '650a23d1094c828098826b7b0313fb317b4fa9002edd7bd4cd03f18e7f2ded66',SOURCES['B'][2][6]),3)}}
def lateral():
    require(sha(URDF)==SHA and all(sha(k)==v for k,v in PINS.items()),'capture B')
    require(match('B',json.loads((B/'session.json').read_text())),'device')
    lo,hi=source('B')[1][1]
    streams={k:[] for k in TOPICS.values()}
    for p in PINS:
        if p.suffix!='.gz':continue
        for b in gzip.decompress(p.read_bytes()).splitlines():
            _,host,topic,payload=json.loads(b)
            require(lo<=host<=hi,'different transport')
            k=TOPICS[topic]
            t,v=decode(k,bytes.fromhex(payload))
            streams[k].append((t,host,v))
    r=dict(joint_names=np.array(NAMES))
    for k,stamp,recv,key in [('cmd','cmd_t','cmd_mono_ns','cmd'),('state','send_ns','mono_ns','state'),
            ('target','raw_target_send_ns','raw_target_mono_ns','raw_target'),('imu','raw_imu_send_ns','raw_imu_mono_ns','raw_imu')]:
        t,h,v=map(np.array,zip(*streams[k]))
        require((np.diff(t)>0).all() and (np.diff(h)>=0).all() and np.isfinite(v).all(),'clock')
        r[stamp],r[recv],r[key]=t,h,v
    for i,f in enumerate(('q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart')):r[f]=r['state'][:,:,i]
    r['pose']=r['q'].copy()
    r['pose'][:,3::4]=r['dq'][:,3::4]
    t,x=r['cmd_t'],r['cmd']
    parts=pulses(x)
    require(len(parts)==8,'SE2 population')
    spans=[]
    for n,(i,j) in enumerate(parts,1):
        require(0<i<j<len(t),'pulse boundary')
        if not x[i:j][:,[0,2]].any() and (x[i:j,1]*x[i,1]>0).all():
            spans.append((f'B{n:02d}',int(t[i]),int(t[j])))
    require(len(spans)==5,'lateral')
    return r,spans
