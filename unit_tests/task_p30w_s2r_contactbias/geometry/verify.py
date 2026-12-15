from pathlib import Path
import json,sqlite3
import numpy as np
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_contactbias.geometry_run import HERE,PREVIOUS,PIN,sha,s,LEGS
from stats import read
p=HERE/'正式'
src=Path('Tools/p30w_motion/s2r_contactbias')
meta=json.loads((p/'来源.json').read_text())
assert sha(PREVIOUS)==meta['previous']==PIN
assert sha(s.URDF)==s.SHA==meta['urdf'] and s.DEVICE==meta['device']
assert sha(src/'level.py')==meta['solver']
for k,h in meta['files'].items():assert sha(s.BASE/k)==h,k
for k,h in meta['code'].items():assert sha((HERE if k.endswith('.md') else src)/k)==h
db=sqlite3.connect(':memory:')
sizes={}
for i,f in enumerate(sorted(p.iterdir())):
    b.inspect_sim(f)
    assert f.read_bytes()==(HERE/'复演'/f.name).read_bytes()
    if f.suffix=='.csv':
        n,_=table(db,f,'geometry_%02d'%i)
        rows=read(p,f.stem)
        assert n==len(rows)
        sizes[f.name]=n
        for r in rows:
            if 'span_mm' in r:
                h=np.array([float(r[c]) for c in LEGS])
                assert abs(h.sum())<1.e-8
                assert abs(np.ptp(h)-float(r['span_mm']))<1.e-8
                assert abs(np.sqrt(np.mean(h*h))-float(r['rms_mm']))<1.e-8
assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
db.close()
print(sizes,sum(sizes.values()))
assert len(sizes)==9 and sum(sizes.values())==898
poses=read(p,'姿态')
times=sorted((int(r['start_ns']),int(r['end_ns'])) for r in poses)
assert len(poses)==24==sum(r['result']=='ok' for r in read(p,'选窗'))
assert all(x[1]<=y[0] for x,y in zip(times,times[1:]))
assert [sum(int(r[c]) for r in poses) for c in ('n_imu','n_q','n_mit')]==[2830,7075,7077]
assert max(float(r['max_mm']) for r in read(p,'旋转复核'))<.00013
def score(rows,modes,k):
    return [round(np.sqrt(np.mean([float(r['rms_mm'])**2 for r in rows if r[k]==m])),3) for m in modes]
d=read(p,'留组')
for mask,expect in [(False,[3.252,4.016,1.803]),(True,[3.488,4.371,1.705])]:
    assert score([r for r in d if (r['held']=='future')==mask],['body','world','both'],'mode')==expect
for f,expect in [('高差',[3.891,4.136,4.281,4.043]),('时间首窗',[3.891,4.544,4.484,4.450])]:
    assert score([r for r in read(p,f) if r['kind']=='Cturn_aborted'],['sr9','fixed','calf','combined'],'arm')==expect
tests=[]
for q in sorted((HERE/'unit_tests/geometry/evidence').glob('*/run.json')):
    run=json.loads(q.read_text())
    log=(q.parent/'stderr.log').read_text().splitlines()
    n=int(log[-3].split()[1])
    if run['phase']=='red':assert run['returncode'] and log[-1]==f'FAILED (failures={n})'
    else:assert run['returncode']==0 and log[-1]=='OK'
    tests.append((run['phase'],n))
assert [n for phase,n in tests if phase=='red']==[11,7,3]
assert [n for phase,n in tests if phase=='green']==[11,7,3]
assert [n for phase,n in tests if phase=='regression']==[21,37]
print(tests,'OK')
