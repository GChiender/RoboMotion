"""Inspect sealed inputs, byte reproducibility, force closure and aggregate metrics."""
from pathlib import Path
import sqlite3,json
import numpy as np
from s2r_legspeed.effort_run import (HERE,OLD,ROOT,PIN,OUTPUT,CLIPS,TIMES,GROUPS,ARMS,KEYS,
    PARTS,PRES,METRICS,sha,src,read)
from s2r_impact.archive_local import b
from s2r_frontier.bundle import table
from stats import rows,rms
p=HERE/'正式'
meta=json.loads((p/'来源.json').read_text())
assert meta['previous']==PIN==sha(OLD.parent/'SHA256SUMS')
assert meta['device']==src.DEVICE and meta['urdf']==sha(src.URDF)==src.SHA and meta['locked_C']==OUTPUT
for name,h in meta['captures'].items():assert sha(src.BASE/name)==h
for name,h in meta['files'].items():assert sha(ROOT/name)==h,name
assert set(x.name for x in p.iterdir())==set(x.name for x in (HERE/'复演').iterdir())
db=sqlite3.connect(':memory:')
counts={}
for i,path in enumerate(sorted(p.iterdir())):
    assert not path.is_symlink() and path.suffix in {'.csv','.json','.md'}
    assert path.read_bytes()==(HERE/'复演'/path.name).read_bytes()
    b.inspect_sim(path)
    if path.suffix=='.csv':
        n,_=table(db,path,'effort_%02d'%i)
        assert n==len(rows(path.stem))
        counts[path.stem]=n
assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
db.close()
assert set(counts)==set(KEYS)|{'汇总'}
assert counts['原点']==4 and counts['相位']==4*4*17 and counts['基线力矩']==4*5*16
assert counts['采样']==4*240*16 and counts['力学']==counts['力矩通道']==4*4*5
assert counts['分轴']==4*counts['接地']==16*counts['轨迹']==16*5*counts['迹线']==16*5*4*len(ARMS)
print(counts,sum(counts.values()))
for q in rows('原点'):
    assert int(q['initial_state'])<=int(q['cut_ns'])<int(q['b_ns'])
    assert int(q['initial_imu'])<=int(q['cut_ns']) and not int(q['sequence_errors'])
for k in ('力矩通道','力学'):
    for r in rows(k):
        assert abs(sum(float(r[name+'_share']) for name in (PARTS if k=='力学' else PRES))-1.)<1.e-10
for c in CLIPS:
    runs=rows('迹线',clip=c)
    assert [r['arm'] for r in runs]==list(ARMS)
    prior,=[r for r in read(OLD/'闭环/轨迹.csv') if r['clip']==c and r['ms']=='480' and r['origin']=='causal' and r['arm']=='raw']
    z=runs[0]
    assert all(z[k]==prior[k] for k in ['initial','trace','commands'])
    assert float(z['velocity_closure'])<1.e-12
    for r in runs:
        if r['arm']!='deep':assert r['initial']==z['initial']
        if not r['arm'].startswith('lag'):assert r['commands']==z['commands']
        assert bool(int(r['uses_measured_leg_input']))==(r['arm'] in ('read20','pd20'))
        assert float(r['actuator_closure'])<1.e-12 and float(r['normal_closure'])<1.e-8
    short=rows('接地',clip=c,arm='no_contact20',ms=20)
    assert len(short)==4 and all(float(r['peak_N'])==0 for r in short)
samples=rows('采样')
assert all(0<=int(r['joint_ns'])-int(r['grid_ns'])<500000 for r in samples)
for z in rows('基线力矩',ms=480):
    sample=[r for r in samples if r['clip']==z['clip'] and r['axis']==z['axis']]
    assert len(sample)==240 and abs(float(z['reading_rms'])-rms(sample,'reading'))<1.e-12
    for field,tag in [('pd0','pd0'),('pd5','pd5'),('history','history'),('act_sim','act'),('pd_same','same')]:
        err=np.array([float(r[field])-float(r['reading']) for r in sample])
        assert abs(float(z[tag+'_err'])-np.sqrt(np.mean(err**2)))<1.e-12
agg=rows('汇总')
scores=rows('轨迹')
for z in agg:
    seq=[r for r in scores if (r['arm'],r['ms'])==(z['arm'],z['ms'])]
    assert tuple(r['clip'] for r in seq)==CLIPS
    for key in METRICS:assert abs(float(z[key])-rms(seq,key))<1.e-12
tests=[]
for f in sorted((HERE/'unit_tests/effort/evidence').glob('*/run.json')):
    run=json.loads(f.read_text())
    logs=(f.parent/'stderr.log').read_text().splitlines()
    n=int(logs[-3].split()[1])
    if run['phase']=='red':
        assert run['returncode'] and logs[-1].startswith('FAILED (failures=')
    else:assert run['returncode']==0 and logs[-1]=='OK'
    tests.append((run['phase'],n))
assert [n for k,n in tests if k=='green']==[13,8,6]
assert [n for k,n in tests if k=='regression']==[27,47,27]
print('tests',tests,'OK')
