"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_interleave.clock import HERE as a,PREVIOUS,PIN,PLAN
from s2r_interleave.view import render
from s2r_linkbudget.order import read,sha
from s2r_linkbudget.budget import WARM,CALL,TTL,MS
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','latest']:
        lines=(a/(source+'.log')).read_text().splitlines()
        assert len(lines)%4==0 and lines
        for i in range(0,len(lines),4):
            name,d=lines[i].split()
            path=Path(d)
            report=load(path/'run.json')
            raw=(path/'stderr.log').read_text().splitlines()
            assert name not in rows and raw[-1]=='OK' and report['returncode']==0 and report['phase']=='regression'
            assert raw[-3].split()[1]==lines[i+1].split()[1] and not any('skipped' in x.lower() and ' ... skipped ' in x for x in raw)
            rows[name]=int(raw[-3].split()[1])
    assert set(rows)==set((a/'suites.txt').read_text().splitlines())
    new=sum(n for s,n in rows.items() if s.startswith(a.parent.name+'/'))
    assert (sum(rows.values())-new,new,len(rows))==(4589,81,340)
    return sum(rows.values()),new,len(rows)

def verify():
    from s2r_interleave import queue,planner,long_check,congestion
    from s2r_interleave.clock import CSV,trace
    from s2r_interleave.pins import TABLE,SUSTAINED
    from s2r_frontier.bundle import check
    from s2r_interleave.catalog import ROOT
    tests,new,groups=suites()
    assert sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    assert sha(CSV)==TABLE and sha(a/'长测/长测.csv')==SUSTAINED
    for sub in ['switch','plane','overlap','repeat']:
        for line in (a.parent/sub/'SHA256SUMS').read_text().splitlines():
            h,p=line.split('  ',1)
            assert sha(Path(p))==h
    fast,slow=(read(a/('评估'+k+'/执行.csv')) for k in ['15','10'])
    visits=read(a/'评估15/到站.csv')
    assert len(fast)==len(slow)==len({v['shape_sha256'] for v in fast})==32
    assert all(v['reason']=='image_deadline' and int(v['fault_ms'])==9460 and v['complete']==v['qualified']=='0' for v in slow)
    assert all(v['reason'] in ('complete','camera_stuck') for v in fast)
    for p,q in zip(fast,slow,strict=True):
        assert p['site']==q['site'] and p['route_sha']==q['route_sha']
        for r in (p,q):
            observed,stations=queue.profile(r['arm'],r['site'])
            assert observed==r and len(stations)==int(r['visits'])
            assert int(r['measured'])+int(r['extrapolated'])==int(r['checked'])
    for hz in (15,10):
        cross=read(a/f'评估{hz}/横穿.csv')
        assert len(cross)==32 and all(float(v['gap_mm'])>0 and float(v['body_overlap_raw_ms'])==0 for v in cross)
    cert=long_check.verify()
    plan=planner.propose(60)
    assert long_check.admit(plan,cert)==load(a/'长测预检.json')
    assert (a/'长测预检.rc').read_text().strip()=='3' and not (a/'长测预检派单').exists()
    assert sum(int(v['late']) for v in read(a/'长测/交接.csv'))==cert['late']
    shifts=read(a/'时序/相移.csv')
    assert len(shifts)==2304 and sum(v['late']=='0' and v['arm']=='overlap15' for v in shifts)==496
    schedules=read(a/'调度/排班.csv')
    assert len(schedules)==300 and schedules[59]['sites'].split(',')==plan['order']
    for item in schedules:
        val=planner.propose(int(item['minutes']))
        assert int(item['estimated'])<=int(item['minutes']) and item['sites']==','.join(val['order'])
    jobs=read(a/'调度/摘要.csv')
    assert len(jobs)==40
    for job in jobs:
        f=a/('调度/'+job['name']+'.json')
        out=load(f)
        assert sha(f)==job['digest'] and not out['device'] and not out['authorized'] and out['state']==job['state']
        assert out['planned']==[s['site'] for s in out['results']]+out['pending']
        assert not out.get('error') and all(z['qualified'] for z in out['results'][:-1])
    dispatched=load(a/'派单实跑.json')
    assert dispatched==dict(load(a/'调度/联合.json'),fresh=True) and dispatched['pending']==['V703']
    assert (a/'派单.rc').read_text().strip()=='3'
    assert not any(p.name=='V703' for p in (a/'派单').rglob('*'))
    page=a/'双摄交错.html'
    assert page.read_text()==render(a) and (a/'浏览器.log').read_text().startswith('PASS')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert not rec['remote_uploaded'] and not inv['remote_uploaded'] and inv['batches']==73
    assert rec['restored_trees']==60 and rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and sha(a/'备份目录.sqlite3')==inv['sha256']
    path=Path(rec['local_receipt']).parents[3]/ROOT
    assert len(check(path))+1==rec['new_paths']
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert db.execute('select count(*),count(distinct family) from inter_map').fetchone()==(32,8)
        assert db.execute('select count(*),sum(late) from inter_delay').fetchone()==(8074,cert['late'])
        assert db.execute('select count(*) from inter_reset').fetchone()==(12,)
        assert db.execute('select count(distinct axis) from inter_axis').fetchone()==(16,)
    return dict(tests=tests,new=new,suites=groups,maps=32,families=8,episodes=64,
          eligible=28,fast=sum(int(v['qualified']) for v in fast),slow=0,confirmed=len(visits),
          queues=dict(Counter(v['state'] for v in jobs)),visits=sum(int(v['approved']) for v in jobs),
          checked=sum(int(v['checked']) for v in fast+slow),sustained=cert['count'],late=cert['late'],
          local=rec['files'],remote=False,simulation_only=True,release=False)
if __name__=='__main__':
    data=verify()
    if sys.argv[1:]==['build']:
        with (a/'summary.json').open('x') as fd:print(json.dumps(data,indent=2),file=fd)
    assert data==load(a/'summary.json')
    print(data)
