"""Audit frozen source, interventions, signs, exposure and no-lookahead histories."""
from pathlib import Path
import sqlite3,json
from collections import defaultdict
import numpy as np
from s2r_firstdiv.long_capture import HERE,PREV,OLD,ROOT,TURN,SEAL,FRAMES,FILES,sha,src
from s2r_firstdiv.long_feedback import ARMS
from s2r_firstdiv.long_supplement import MODES
from s2r_impact.archive_local import b
from s2r_frontier.bundle import table
from stats import rows,item,subset,metrics

p=HERE/'正式'
meta=json.loads((p/'来源.json').read_text())
assert meta['turn73']==TURN==sha(OLD.parent/'SHA256SUMS')
assert meta['layer73']==SEAL==sha(PREV/'SHA256SUMS')
assert meta['device']==src.DEVICE and meta['urdf']==sha(src.URDF)==src.SHA
for name,h in meta['source'].items():assert sha(src.BASE/name)==h
for name,h in meta['dependencies'].items():assert sha(ROOT/name)==h
for name,h in meta['code'].items():assert sha((HERE if name.endswith('.md') else ROOT/'Tools/p30w_motion/s2r_firstdiv')/name)==h
assert set(x.name for x in p.iterdir())==set(x.name for x in (HERE/'复演').iterdir())
db=sqlite3.connect(':memory:')
counts={}
for i,path in enumerate(sorted(p.iterdir())):
    assert not path.is_symlink() and path.suffix in {'.csv','.json','.md'}
    assert path.read_bytes()==(HERE/'复演'/path.name).read_bytes()
    b.inspect_sim(path)
    if path.suffix=='.csv':
        n,_=table(db,path,'long_%02d'%i)
        assert n==len(rows(p,path.stem))
        counts[path.stem]=n
assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
db.close()
assert len(counts)==9 and sum(counts.values())==31208
print(counts,sum(counts.values()))
primary=rows(p,'时刻')
extra=rows(p,'预跑与关节')
old=rows(OLD,'轨迹')
known=rows(OLD,'失配')
oldtag=rows(OLD,'原始标签')
total=rows(p,'汇总')
for group,data,name in [('primary',primary,'各轴'),('additional',extra,'补查各轴')]:
    scores=rows(p,name)
    assert len(data)==96 and len(scores)==672
    for frame in FRAMES:
        for key in FILES:
            ref=item(old,shift=-2,arm=frame,clip=key)
            t0=item(known,arm=frame,clip=key)
            tag=item(oldtag,clip=key)
            block=subset(data,clip=key,frame=frame)
            assert len(block)==12
            pins={r['mode']:r for r in block}
            off=pins['off']
            assert off['trace']==ref['trace'] and off['observed']==ref['observed']
            assert all(off[k]==t0[k] for k in ('tilt3_ms','tilt10_ms','tilt30_ms','contact_ms','first_geom','contact_samples'))
            for m,r in pins.items():
                assert r['status']=='aborted' and r['reason']==tag['reason']
                assert r['seed_ns']==ref['seed_ns'] and r['tape']==ref['tape']
                if not m.startswith('warm'):assert r['history']==ref['history']
            if group=='primary':
                assert set(pins)==set(ARMS)
                for k in ('trace_480','cmd_480'):
                    assert pins['first480'][k]==pins['first2s'][k]==pins['joint'][k]
                for k in ('trace_2000','cmd_2000'):
                    assert pins['first2s'][k]==pins['joint'][k]
                    assert pins['after2s'][k]==off[k]
                for r in block:
                    assert float(r['nominal_peak_N'])<=float(r['max_delta_N'])+1e-8
                    assert float(r['request_speed_max'])<=float(r['wheel_cap'])+1e-8
            else:
                assert set(pins)==set(MODES)|{'off','warm120','warm500','warm1000'}
                for m,r in pins.items():
                    assert 0<=int(r['start_ns'])-int(r['seed_imu_ns'])<500000
                    assert int(r['start_ns'])<=int(r['seed_ns'])
                    assert (int(r['seed_ns'])-int(r['start_ns']))%500000==0
                    assert float(r['request_peak'])<=float(r['kp'])/2+1e-8
                    assert not int(r['contact_pre'])
                for duration in [40,120,240,480]:
                    a,b1=[item(scores,clip=key,frame=frame,mode=m,horizon=duration)
                        for m in ('all3','short')]
                    assert all(a[k]==b1[k] for k in a if k!='mode')
    for r in subset(total,source=group):
        q=subset(scores,frame=r['frame'],mode=r['mode'],horizon=r['horizon'])
        assert len(q)==4 and {x['clip'] for x in q}==set(FILES)
        for field in ['hip','leg8','wheel','tilt','yaw','gyro','pitch_rms','roll_rms']:
            v=np.sqrt(np.mean([float(x[field])**2 for x in q]))
            assert abs(float(r[field])-v)<1.e-12
    print(group,'clear',[(r['frame'],r['clip'],r['mode']) for r in data if not r['contact_ms']])
bins=defaultdict(list)
for r in rows(p,'分时'):bins[(r['clip'],r['frame'],r['mode'])].append(r)
assert len(bins)==96
for r in primary:
    values=bins[(r['clip'],r['frame'],r['mode'])]
    assert len(values)==int(r['end_ms'])//40
    assert [int(x['ms0']) for x in values]==list(range(0,40*len(values),40))
    for k,h in [('hip',.02),('thigh',.02),('calf',.02),('speed',.15),('gyro',.05),('tilt',1.),('yaw',1.)]:
        first=next((x['ms0'] for x in values if float(x[k])>h),'')
        assert first==r[k+'_bin_ms']
for x in rows(p,'先后'):
    if float(x['scale'])!=1.:continue
    v=item(primary,clip=x['clip'],frame=x['frame'],mode='off')
    assert float(x['first_hold_ms'])==min(float(v[k]) for k in v if k.endswith('_held_ms') and v[k])
    assert float(x['first_hold_ms'])<float(v['tilt3_ms'])<float(v['contact_ms'])
tests=[]
for f in sorted((HERE/'unit_tests/long/evidence').glob('*/run.json')):
    run=json.loads(f.read_text())
    logs=(f.parent/'stderr.log').read_text().splitlines()
    n=int(logs[-3].split()[1])
    if run['phase']=='red':
        assert run['returncode'] and logs[-1]==f'FAILED (failures={n})'
    else:assert run['returncode']==0 and logs[-1]=='OK'
    tests.append((run['phase'],n))
for phase in ('red','green'):assert [n for k,n in tests if k==phase]==[17,12,11,7]
assert [n for k,n in tests if k=='regression']==[47,42,21]
print('tests',tests,'OK')
