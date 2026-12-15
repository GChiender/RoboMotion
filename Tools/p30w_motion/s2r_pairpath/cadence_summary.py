"""Human-facing counts and traceable checks before release."""
from pathlib import Path
import sys,json
from .cadence_run import real,require,sha,PIN

def export(folder):
    def values(path):
        def cast(v):
            if not v:return None
            try:return int(v)
            except ValueError:
                try:return float(v)
                except ValueError:return v
        return [{k:cast(v) for k,v in row.items()} for row in real.load_rows(folder/(path+'.csv'))]
    def keyed(path,key='clip'):
        return {x[key]:x for x in values(path)}
    full=keyed('全场','session')
    clocks=keyed('闭环')
    raw=values('原包')
    cover=dict(files=sum(r['files'] for r in full.values()),packets=sum(r['packets'] for r in full.values()),
               flags=sum(r['flags'] for r in full.values()),pairs=sum(r['pairs'] for r in full.values()))
    require(cover['flags']==sum(v['flags'] for v in clocks.values()) and
            cover['pairs']==sum(v['merge'] for v in clocks.values()),'interval coverage')
    for k in ('imu','target','state'):
        require(all(v[k+'_equal']==v[k+'_n']==v[k+'_directed'] for v in raw),k)
        cover[k+'_matched']=sum(v[k+'_equal'] for v in raw)
        cover[k+'_max_ms']=max(v[k+'_max_ms'] for v in raw)
    cover['mit_jumps']=sum(v['mit_jumps'] for v in raw)
    cover['nonzero_errors']=sum(v['nonzero_errors'] for v in raw)
    onset={}
    for k in clocks:
        times={v['signal']:v['first_ms'] for v in values('时延') if v['clip']==k}
        require(times['quaternion']==times['causal'],'rotation onset changed')
        if 'sim_gyro' in times and times['gyro'] is not None and times['sim_gyro'] is not None:
            times['sim_minus_gyro_ms']=times['sim_gyro']-times['gyro']
        onset[k]=times
    direction=values('方向')
    opposed={sig:sum(v['opposed'] for v in direction if v['signal']==sig) for sig in sorted(set(v['signal'] for v in direction))}
    d=values('姿态')
    def score(kind,k):
        rows=[x[k] for x in d if x['clip'].startswith('D') and x['method']==kind]
        require(len(rows)==4,'D clips')
        return sum(rows)/4
    means={m:{k:score(m,k) for k in ('yaw_rmse','tilt_rmse')} for m in ('raw','gyro_sub')}
    report=dict(parent=PIN,offline=True,independent_holdout=False,source_changed=False,policy_changed=False,
        primary_threshold_rads=.4,alternate_threshold_rads=.12,units=dict(angle='deg',speed='rad/s',delay='ms'),
        full=full,coverage=cover,clocks=clocks,first_ms=onset,opposed=opposed,D_avg_deg=means,
        challenge=values('仿真角速'),turn60=values('低速复核')[0],
        sources={f.name:sha(f) for f in sorted(folder.iterdir()) if f.name=='来源.json' or f.suffix=='.csv'})
    with (folder/'汇总.json').open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print('coverage',cover,'opposed',opposed,'D',means)

if __name__=='__main__':export(Path(sys.argv[1]))
