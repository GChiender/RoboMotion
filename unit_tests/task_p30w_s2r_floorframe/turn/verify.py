"""Re-read bytewise outputs, prior signatures, archived command times, group RMS and thresholds."""
from pathlib import Path
from collections import defaultdict
import json,sqlite3
import numpy as np
from stats import load,picks,only
from s2r_floorframe.turn_source import HERE,src,sha,frozen,P72,G72,FILES
from s2r_floorframe.turn_math import MS
from s2r_floorframe.turn_score import LIMITS
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
p=HERE/'正式'
meta=json.loads((p/'来源.json').read_text())
assert meta['inputs']==frozen() and meta['parent']==P72 and meta['geometry']==G72
assert len(meta['original'])==2 and meta['urdf']==src.SHA==sha(src.URDF)
assert meta['device']==src.DEVICE
for name,h in meta['files'].items():assert sha(src.BASE/name)==h
for name,h in meta['code'].items():
    f=HERE/name if name=='plan.md' else Path('Tools/p30w_motion/s2r_floorframe')/name
    assert sha(f)==h
sizes={}
with sqlite3.connect(':memory:') as db:
    for i,f in enumerate(sorted(p.iterdir())):
        b.inspect_sim(f)
        assert f.read_bytes()==(HERE/'复演'/f.name).read_bytes()
        if f.suffix=='.csv':
            n,_=table(db,f,'turn_%02d'%i)
            assert n==len(load(p,f.stem))
            sizes[f.name]=n
    assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
db.close()
print(sizes,sum(sizes.values()))
assert len(sizes)==11
source=load(p,'原始标签')
assert [r['clip'] for r in source]==list(FILES)
assert [r['reason'] for r in source]==['实测转角超过目标容差','IMU 停稳角超出目标容差']+['IMU 检测到反向旋转']*2
assert all(r['status']=='aborted' for r in source)
assert min(int(x['start_ns']) for x in source)>max(meta['calibration']['cuts'].values())
traces=load(p,'轨迹')
groups=defaultdict(list)
for r in traces:
    groups[r['clip'],r['shift'],r['seed_ns']].append(r)
    assert int(r['joint_last'])<=int(r['seed_ns'])
    assert 110*MS<=int(r['seed_ns'])-int(r['source_first'])<=130*MS
    assert (r['command']==r['tape']) != r['arm'].endswith('55')
    assert np.isclose(np.linalg.norm([float(r[k]) for k in ['gx','gy','gz']]),9.81)
assert len(groups)==280
for vals in groups.values():
    assert len({v['arm'] for v in vals})==len(vals)==12
    assert len({v['command'] for v in vals})==1
    assert len({v['tape'] for v in vals})==2
for k in FILES:
    for arm in ('gap120','half','body','world','mix','smooth','mix55'):
        z=picks(traces,clip=k,shift=0,arm=arm)[0]
        q=only(traces,clip=k,shift=-2,arm=arm)
        assert z['seed_ns']==q['seed_ns'] and z['history']==q['history']
turn=load(p,'逐窗')
summary=load(p,'分组')
for shift,num in [(0,70),(150,70),(300,66),(450,66)]:
    subset=picks(turn,shift=shift,ms=480)
    for arm in sorted(set(r['arm'] for r in subset)):
        rows=picks(subset,arm=arm)
        assert len(rows)==num
        for r in rows:
            assert 0<=float(r['imu_match_us'])<500 and 0<=float(r['joint_match_us'])<500
            assert int(r['seed_ns'])+480*MS<int(only(source,clip=r['clip'])['stop_ns'])
        met=only(summary,shift=shift,ms=480,cohort='all',arm=arm)
        assert sum(all(float(r[k])<=v for k,v in LIMITS.items()) for r in rows)==int(met['all_ok'])
        for k in ['hip','wheel','gyro','tilt','yaw','dv_xy']:
            y=[np.mean([float(r[k])**2 for r in rows if r['clip']==c]) for c in FILES]
            assert abs(np.sqrt(np.mean(y))-float(met[k]))<1.e-12
for arm in ('gap120','mix'):
    row=only(summary,shift=0,cohort='all',arm=arm,ms=480)
    print(arm,*[row[k] for k in ('hip','wheel','gyro','tilt','all_ok')])
    assert row['all_ok']=='0'
timeline=load(p,'整段分时')
lost=load(p,'失配')
for r in load(p,'整段'):
    tag=dict(clip=r['clip'],arm=r['arm'])
    z=picks(timeline,**tag)
    summary=only(lost,**tag)
    assert sum(int(x['span_ms']) for x in z)==int(r['ms'])
    assert sum(int(x['contact_n']) for x in z)==int(summary['contact_samples'])
    for field in ['tilt','yaw']:
        vals=sum(float(x[field])**2*int(x['n_i']) for x in z if int(x['n_i']))
        assert abs(np.sqrt(vals/int(r['i_n']))-float(r[field]))<1.e-9
tests=[];extra=0
for f in sorted((HERE/'unit_tests/turn/evidence').glob('*/run.json')):
    run=json.loads(f.read_text())
    lines=(f.parent/'stderr.log').read_text().splitlines()
    n=int(lines[-3].split()[1])
    if run['phase']=='red':
        assert run['returncode']
        if lines[-1]=='FAILED (failures=13, errors=1)':
            assert n==14 and 'TypeError: cannot unpack non-iterable bool object' in lines
            extra+=1
            continue
        assert lines[-1]==f'FAILED (failures={n})'
    else:assert run['returncode']==0 and lines[-1]=='OK'
    tests.append((run['phase'],n))
assert extra==1
assert [n for phase,n in tests if phase=='red']==[13,14,9,6]
assert [n for phase,n in tests if phase=='green']==[13,14,9,6]
assert [n for phase,n in tests if phase=='regression']==[42,21,6]
print('runs',tests,'OK')
