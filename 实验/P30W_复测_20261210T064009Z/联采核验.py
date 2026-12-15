from pathlib import Path
from collections import Counter, defaultdict
import gzip,json,re,hashlib
import numpy as np
p=Path('复采')
read=lambda f:json.loads(f.read_text())
def network(f):
    items=json.loads(next(l for l in Path('通信',f+'.log').open() if l.startswith('[{')))
    return {x['ifname']:{**x['linkinfo']['info_xstats'],**{d+'_'+k:v for d in ['tx','rx'] for k,v in x['stats64'][d].items() if k in ('packets','errors','dropped','over_errors')}} for x in items}
s0,s1=map(network,['before','after'])
busnames=['can2','can3']
d={i:{k:v-s0[i][k] for k,v in s1[i].items()} for i in busnames}
report=dict(interface_191s_delta=d)
ids=['000','400','001','002','003','004','005','006','407','408']
times=defaultdict(list)
summary=read(p/'can/summary.json')
stages=[{k:Counter() for k in busnames} for _ in range(3)]
segs=sorted((p/'can').glob('can-*.log.gz'))
assert len(segs)==6
for ix,f in enumerate(segs):
    with gzip.open(f,'rt',encoding='ascii') as fh:
        for line in fh:
            raw,bus,body=line.split()
            id,_,payload=body.partition('#')
            ts=int(raw[1:-1].replace('.',''))
            counter=stages[ix//2][bus]
            counter['frames']+=1
            if id=='20000004':
                counter['notice']+=1
                counter[{'08':'tx_warning','20':'tx_passive','40':'active','01':'rx_overflow'}.get(payload[2:4],payload[2:4])]+=1
            elif id not in ids:counter[id]+=1
            else:
                times[bus+'_'+id].append(ts)
                if id in ['400','000','407','408']:counter[id]+=1
for b in busnames:
    assert sum(x[b]['frames'] for x in stages)==summary['frames'][b]
    assert sum(x[b]['notice'] for x in stages)==summary['error_frames'][b]
report['stages_60s']=stages
def gaps(a,t):
    ix=np.nonzero(np.diff(a)>t)[0]
    return [[int(a[i]),int(a[i+1]-a[i])] for i in ix]
report['bus_gaps_start_us_and_width_us']={k:gaps(np.array(v),5000) for k,v in times.items() if k[-3:] in ('000','400','407','408')}
report['kernel_between_snapshots']=Counter(x.split()[4][:-1]+'_'+x.split()[5] for x in Path('通信/kernel.log').read_text().splitlines() if 'mcp251' in x and 3907.19<float(x.split(']')[0][1:])<4098.69)
streams=Counter()
status=set()
source=defaultdict(list)
events=[]
for directory in sorted((p/'telemetry').glob('0*')):
    ch=read(directory/'channels.json')
    detail=read(directory/'summary.json')
    assert not ch['omitted'] and ch['frames']=={k:s['count'] for k,s in detail['streams'].items()}
    streams.update(ch['frames'])
    for x in detail['states'].get('latentos/main/mc/status',[]):status.add(tuple(x))
    with np.load(directory/'state.npz',allow_pickle=False) as f:
        assert f['source_sha256']==hashlib.sha256((directory/'decoded.jsonl.gz').read_bytes()).hexdigest()
        for k in ['raw_imu','raw_imu_send_ns','raw_imu_mono_ns','send_ns','mono_ns','raw_target_send_ns','all_valid','q','dq','err_num','state_num','raw_cmd']:
            source[k].append(f[k])
    if any(t.endswith('/event') for t in ch['frames']):
        with gzip.open(directory/'decoded.jsonl.gz','rb') as fh:
            for l in fh:
                if b'/event"' in l:
                    a,m,t,v=json.loads(l)
                    events.append([v['send_time_ns'],t,v['message']])
a={k:np.concatenate(v) for k,v in source.items()}
report.update(topics=streams,frames=sum(streams.values()),n_topics=len(streams),states=sorted(status),events=events,all_valid=int(a['all_valid'].sum()),err_frames=int(np.any(a['err_num']!=0,axis=1).sum()),motor_status=np.unique(a['state_num']).tolist(),imu_unique=len(np.unique(a['raw_imu'],axis=0)),peak_cmd=abs(a['raw_cmd']).max(axis=0).tolist(),peak_dq=float(abs(a['dq']).max()),peak_travel=float(np.ptp(a['q'],axis=0).max()))
for k in ['raw_imu_send_ns','raw_imu_mono_ns','send_ns','mono_ns','raw_target_send_ns']:
    ar=a[k]
    t=np.diff(ar)
    assert min(t)>0
    report[k]=dict(n=len(ar),rate_hz=1e9/t.mean(),p50_ms=np.median(t)/1e6,max_ms=t.max()/1e6,gaps_gt_10ms=gaps(ar,10000000))
assert streams['latentos/joint_state']==len(a['q']) and streams['latentos/imu']==len(a['raw_imu'])
Path('联采核验.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print({k:v for k,v in report.items() if k not in ['bus_gaps_start_us_and_width_us','topics','raw_imu_mono_ns','mono_ns']})
