"""Read-only checks on original clocks, model sample tables and catalog."""
import csv,sqlite3,sys,json
from pathlib import Path
import numpy as np
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_hipphase.source import read,sha,HERE as old
from s2r_driveclock import recording as raw
from s2r_hipphase.gait_math import modes
from s2r_wheelphase import phase_run as runner
root=Path(__file__).resolve().parent
folder=root/'正式'
replay=Path(sys.argv[1]) if len(sys.argv)>1 else root/'重算'
proof=json.loads((folder/'摘要.json').read_text())
assert __debug__ and sha(old.parent/'SHA256SUMS')==proof['parent'] and sha(runner.URDF)==proof['urdf']
for p in sorted(folder.iterdir()):
    b.inspect_sim(p)
    if p.suffix in ('.csv','.json'):
        assert p.read_bytes()==(replay/p.name).read_bytes()
for name,value in proof['code'].items():
    if name=='plan.md':f=root/name
    elif name=='joint_response.py':f=Path(runner.jr.__file__)
    else:f=Path(runner.__file__).with_name(name)
    assert sha(f)==value
cx=sqlite3.connect(':memory:')
d={}
for i,(k,n) in enumerate(proof['rows'].items()):
    p=folder/(k+'.csv')
    d[k]=read(p)
    assert table(cx,p,'phase'+str(i))[0]==len(d[k])==n
    print(k,n)
assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
jobs,files=raw.records()
assert files==proof['source']
oldrows=read(old.parent/'gait/正式/逐周期.csv')
for job in jobs:
    clip,on,off,r,a,perm,*_=raw.extract(*job)
    mt=r['raw_target_send_ns'];m=r['raw_target'][:,perm]
    jt=r['send_ns'];s=r['state'][:,perm]
    rows=lambda n:[x for x in d[n] if x['clip']==clip]
    stamp=int(rows('输入')[0]['real'])
    z=mt.searchsorted(stamp)
    assert mt[z]==stamp and (m[z,12:,4]==3).all() and (m[z-1,12:,4]==5).all()
    for j,n in enumerate(a['names']):
        obs=[x for x in rows('边沿') if x['axis']==n]
        assert len(obs)==6 and len({tuple((k,v) for k,v in w.items() if k.startswith('actual_')) for w in obs})==1
        y=obs[0]
        assert y['alone']=='0' and y['changes']=='16'
        if y['actual_status']!='estimated':continue
        at=jt.searchsorted(int(y['actual_first_ns']))
        assert jt[at]==int(y['actual_first_ns']) and jt[at+2]==int(y['actual_confirm_ns'])
        assert (jt[at]-stamp)/1e6==float(y['actual_high_ms'])
        center=np.median(s[(jt>=stamp-30000000)&(jt<stamp),j,1])
        assert np.all((s[at:at+3,j,1]-center)*np.sign(float(y['actual_effort_nm']))>=float(y['actual_threshold']))
    for field in ['ufront','qdiag']:
        u=[(x['real_ms'],x['sim_ms']) for x in rows('过零') if x['channel']==field]
        v=[(x['real_ms'],x['sim_ms']) for x in oldrows if x['clip']==clip and x['reference']==field]
        assert u==v
    turns=[x for x in rows('过零') if x['channel']=='wheel' and x['real_ms']]
    if not rows('局部重播'):continue
    speed=[x for x in rows('过零') if x['channel']=='speed' and x['real_ms']]
    for p,q in zip(turns,speed,strict=True):
        x=[r for r in rows('局部重播')+rows('延时敏感性') if r['ordinal']==p['ordinal']]
        assert len(x)==6
        for a in x:
            assert int(a['event_ns'])==on+int(p['real_ms'])*1000000
            assert int(a['joint_ns'])<=int(a['imu_ns'])<=int(a['event_ns'])-int(a['age_ms'])*1000000
            assert int(a['actual_ms'])==int(q['real_ms'])-int(p['real_ms'])
            assert int(a['error_ms'])==int(a['pred_ms'])-int(a['actual_ms'])
all_local=d['局部重播']+d['延时敏感性']
for age in ('120','200'):
    controls=[[x for x in all_local if x['age_ms']==age and x['inside']=='1' and x['wheel_delay_ms']==lag] for lag in ('0','5.5','10')]
    assert all(len(v)==33 for v in controls)
    for p,q,r in zip(*controls,strict=True):
        assert p['event_ns']==q['event_ns']==r['event_ns'] and p['joint_ns']==q['joint_ns']==r['joint_ns']
        assert float(p['wheel'])>float(q['wheel'])
    for group in controls:
        print(age,group[0]['wheel_delay_ms'],*[round(float(np.mean([abs(float(x[k])) for x in group])),7) for k in ('wheel','hip','leg','gyro','error_ms')])
print('OK',sum(proof['rows'].values()))
