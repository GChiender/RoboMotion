from pathlib import Path
import numpy as np,gzip,json,re,hashlib
from collections import Counter, defaultdict

def stats(ar):
    return dict(zip(['min','p50','p95','p99','max'],np.percentile(ar,[0,50,95,99,100]).tolist()))

def verify(name):
    p=Path('对齐')
    src=p/(name+'.jsonl.gz')
    a=np.load(p/(name+'.npz'),allow_pickle=False)
    assert hashlib.sha256(src.read_bytes()).hexdigest()==a['source_sha256']
    times=a['send_ns']
    assert (np.diff(times)>0).all()
    n=len(times)
    assert a['q'].shape==(n,16)
    report=dict(total=n,unique_status=np.unique(a['state_num']).tolist(),motor_error_rows=int(np.any(a['err_num'],axis=1).sum()),imu=len(a['raw_imu']),target=len(a['raw_target']),all_valid=int(a['all_valid'].sum()),q_travel_max=float(np.ptp(a['q'],axis=0).max()),cmd_absmax=abs(a['raw_cmd']).max(axis=0).tolist(),joint_send_interval_ms=stats(np.diff(times)/1e6),imu_send_interval_ms=stats(np.diff(a['raw_imu_send_ns'])/1e6),imu_rx_interval_ms=stats(np.diff(a['raw_imu_mono_ns'])/1e6))
    for k in ('target','cmd','imu'):
        keep=a[k+'_valid']
        loc=a[k+'_index'][keep]
        assert (loc>=0).all() and (times[keep]>=a['raw_'+k+'_send_ns'][loc]).all() and (a['mono_ns'][keep]>=a['raw_'+k+'_mono_ns'][loc]).all()
        assert np.isfinite(a[k][keep]).all() and np.isnan(a[k][~keep]).all()
        report[k+'_valid']=int(keep.sum())
    assert np.array_equal(a['all_valid'],a['target_valid'] & a['cmd_valid'] & a['imu_valid'])
    msgs=Counter()
    events=[]
    modes=set()
    for d in sorted(Path(name,'telemetry').glob('0*')):
        ch=json.loads((d/'channels.json').read_text())['frames']
        det=json.loads((d/'summary.json').read_text())
        assert ch=={k:v['count'] for k,v in det['streams'].items()}
        modes.update(tuple(x) for x in det['states'].get('latentos/main/mc/status',[]))
        msgs.update(ch)
    report.update(count=sum(msgs.values()),topics=msgs,states=sorted(modes))
    assert n==msgs['latentos/joint_state'] and report['imu']==msgs['latentos/imu']
    raw=defaultdict(list)
    for stamp,value in zip(a['raw_imu_send_ns'],a['raw_imu']):
        raw[tuple(value)].append(int(stamp))
    matches=defaultdict(list)
    with gzip.open(src,'rb') as f:
        for l in f:
            if b'/debug_imu"' in l:
                _,_,topic,x=json.loads(l)
                v=tuple(x[f][i] for f,axes in [('acceleration','xyz'),('angular_velocity','xyz'),('quaternion','xyzw')] for i in axes)
                dt=[x['send_time_ns']-t for t in raw.get(v,()) if abs(x['send_time_ns']-t)<50000000]
                if len(dt)==1: matches[topic].append(dt[0])
            elif b'/event"' in l:
                _,_,topic,x=json.loads(l)
                events.append([x['send_time_ns'],topic,x['message']])
    report['identical_imu_debug_minus_raw_ms']={k:dict(count=len(v),out_of=msgs[k],delta=stats(np.array(v)/1e6)) for k,v in matches.items()}
    report['events']=events
    print(name,{k:v for k,v in report.items() if k not in ('events','topics')},len(events))
    return report
out={name:verify(name) for name in ['复采','既有150秒']}
Path('对齐/核验.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
