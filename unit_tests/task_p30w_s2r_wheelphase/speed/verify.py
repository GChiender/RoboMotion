"""Read back numerical summaries, trial inputs and native evidence. Never writes source data."""
import json,sqlite3,sys,re
from pathlib import Path
import numpy as np
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_wheelphase.speed_run import HERE,LAST,PIN,sha,URDF,SHA,OLD
from stats import take,count,rms
p=HERE/'正式'
meta=json.loads((p/'来源.json').read_text())
assert sha(LAST/'SHA256SUMS')==PIN==meta['manifest'] and meta['urdf']==sha(URDF)==SHA
assert sha(OLD)==meta['sr9_csv']
for k,v in meta['files'].items():
    assert sha((Path.home() / 'Workspace/RoboDog/实验')/k)==v
for k,v in meta['code'].items():
    f=(HERE/k) if k.endswith('.md') else Path('Tools/p30w_motion/s2r_wheelphase')/k
    assert sha(f)==v
db=sqlite3.connect(':memory:')
sizes={}
for i,f in enumerate(sorted(p.iterdir())):
    b.inspect_sim(f)
    if f.suffix!='.md':
        assert f.read_bytes()==(HERE/'复演'/f.name).read_bytes()
    if f.suffix=='.csv':
        num,_=table(db,f,'speed_%02d'%i)
        assert num==len(take(f.stem))
        sizes[f.name]=num
assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
db.close()
assert len(sizes)==6
print(sizes,sum(sizes.values()))
g=take('逐窗')
for r in g:
    assert int(r['end_ns'])-int(r['start_ns'])==round(float(r['elapsed_ms'])*1.e6)
    assert 116<float(r['elapsed_ms'])<124
    assert bool(r['norm_xy'])==bool(int(r['valid']))
    if r['norm_xy']:
        test=np.hypot(float(r['est_dx'])-float(r['ref_dx']),float(r['est_dy'])-float(r['ref_dy']))
        assert np.isclose(float(r['norm_xy']),test,atol=1e-12,rtol=1e-12)
for r in take('增量',duration_ms=120,tail=0,phase='run'):
    if r['method'] not in ('low','pair','screened','mid','two'):continue
    z=[q for q in g if all(q[k]==r[k] for k in ('clip','method','side'))]
    assert int(r['total'])==len(z)
    z=[q for q in z if q['valid']=='1']
    assert int(r['valid'])==len(z)
    if z:
        assert abs(rms(z,'norm_xy')-float(r['gap_xy']))<.00000051
        assert abs(rms(z,'zero_xy')-float(r['gap_zero']))<.00000051
    else:assert not r['gap_xy'] and not r['gap_zero']
for side,low,pair in [('measured',3140,989),('sim',9130,9130)]:
    rr=take('支撑',side=side,kind='lateral',phase='run')
    assert [count(rr,k) for k in ('n','low_pair','screened')]==[9130,low,pair]
    assert count(rr,'low_pair')+count(rr,'low_one')==9130
    rr=take('增量',side=side,kind='lateral',phase='run',method='pair',duration_ms=120,tail=0)
    assert count(rr,'valid')==150
    assert rms(rr,'gap_xy')==(.405847 if side=='measured' else .000347)
    print(side,count(rr,'valid'),rms(rr,'gap_xy'),rms(rr,'gap_zero'))
for level in (0,1):
    rr=take('时序',mode='cap',kind='lateral',method='two',level=level)
    assert count(rr,'low_pair')==(4033 if level else 9130)
    assert rms(rr,'speed_rms')==(.330543 if level else .043604)
    print(level,count(rr,'low_pair'),rms(rr,'speed_rms'))
tests=[]
for path in sorted((HERE/'unit_tests/speed/evidence').glob('*/run.json')):
    run=json.loads(path.read_text())
    logs=(path.parent/'stderr.log').read_text().splitlines()
    n=int(logs[-3].split()[1])
    assert all("skip" not in x for x in logs)
    if run['phase']=='red':
        assert run['returncode'] and logs[-1]==f'FAILED (failures={n})'
    else:assert run['returncode']==0 and logs[-1]=='OK'
    tests.append((run['phase'],n))
print(tests)
assert sum(n for phase,n in tests if phase=='red')==37
assert sum(n for phase,n in tests if phase=='green')==37
assert [n for phase,n in tests if phase=='regression']==[33,12,10,38,37]
print('OK')
