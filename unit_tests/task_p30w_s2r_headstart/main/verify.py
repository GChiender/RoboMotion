"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_headstart.clock import HERE as a,PREVIOUS,PIN,PLAN
from s2r_headstart.view import render
from s2r_linkbudget.order import read,sha
from s2r_linkbudget.budget import WARM,CALL,TTL,MS
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','补0','补1','final_suite']:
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
    assert (sum(rows.values())-new,new,len(rows))==(4852,140,353)
    return sum(rows.values()),new,len(rows)

def verify():
    from s2r_headstart import clock,trial
    from s2r_headstart.catalog import ROOT
    from s2r_frontier.bundle import check
    tests,new,groups=suites()
    assert sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    stats={}
    for arm in ('ahead','stall'):
        ticks=clock.trace(arm)
        t=trial.expiration(list(trial.schedule(arm).values()))
        assert len(ticks)==8074 and (t==539460 if arm=='ahead' else 45000<=t<45300)
        d=read(a/('评估'+arm)/'执行.csv')
        assert len({r['shape_sha256'] for r in d})==len(d)==32
        assert len(read(a/('评估'+arm)/'横穿.csv'))==32
        for r in d:
            assert r['axes']=='16' and r['extrapolated']=='0'
            assert int(r['expected_ms'])==t and int(r['checked'])==int(r['measured'])
            if arm=='stall':
                assert r['revoked']=='1' and r['qualified']==r['complete']=='0' and int(r['fault_ms'])==t
            if r['qualified']=='1':
                assert r['visits']=='3' and r['pending_capture']=='0' and r['complete']=='1' and not r['fault_ms']
                assert float(r['home_mm'])<=80 and abs(float(r['home_deg']))<=5
        stats[arm]=dict(expiry=t,reasons=dict(Counter(x['reason'] for x in d)),**{
            k:sum(int(r[k]) for r in d) for k in ['complete','qualified','visits','pending_capture','checked','cross_covered','revoked']},
            **{k:max((abs(float(r[k])) for r in d if r[k]),default=None) for k in
             ['travel_mm','quiet_ms','zero_ms','yaw_deg','home_mm','home_deg']})
    slots=read(a/'调度/排班.csv')
    jobs=read(a/'调度/摘要.csv')
    assert len(slots)==300 and len(jobs)==40 and not any(int(r['ready']) for r in slots)
    for r in jobs:
        f=a/'调度'/(r['name']+'.json')
        assert sha(f)==r['digest']
        out=load(f)
        assert not out['authorized'] and not out['device'] and out['simulation'] and not out['live_provider']
        assert out['coordinator']=='LangGraph' and out['model_calls']=='scripted'
        assert [x['site'] for x in out['results']]+out['pending']==out['planned']
        assert len(out['events'])==2*len(out['results']) and out['events'][-1]['action']==r['state']
        if out['state']=='COMPLETED':assert not out['pending'] and not out['unfinished']
    for n in ('单图预检','长测预检'):
        pre=load(a/(n+'.json'))
        assert pre['state']=='REVIEW' and pre['late']==1 and not pre['order']
    assert load(a/'单图预检.json')==load(a/'自动预检.json') and not (a/'自动').exists()
    for title,ref in [('派单','派单回看.json'),('联合实跑','调度/联合.json')]:
        receipt=load(a/title/'receipt.json')
        compared=load(a/ref)
        assert receipt['fresh'] and not compared['fresh'] and receipt['pending']==compared['pending']
        assert receipt['results']==compared['results'] and receipt['events']==compared['events']
        assert receipt['events']==[json.loads(x) for x in (a/title/'events.jsonl').read_text().splitlines()]
    assert load(a/'派单实跑.json')['pending']==['V703']
    assert (a/'先到计算.html').read_text()==render(a)
    interruptions=read(a/'中断.csv')
    assert len(interruptions)==32 and all(x['expired']==x['revoked']=='1' for x in interruptions)
    assert sum(int(x['late']) for x in read(a/'处理/逐对.csv'))==1
    hot=read(a/'处理/短测.csv')
    assert len(hot)==6 and sum(int(x['late']) for x in hot)==1
    assert all(int(x['changes'])==int(x['crops'])==0 for x in hot)
    e=a.parent/'slip/正式'
    replay=read(e/'回放.csv')
    assert len(replay)==78 and len(read(e/'关节.csv'))==1248 and len(read(e/'转角.csv'))==6318
    for key in {x['key'] for x in replay}:
        samples=[x for x in replay if x['key']==key]
        assert len(samples)==6 and len({(r['target'],r['hold'],r['measured']) for r in samples})==1
    from s2r_headstart.span import spans
    assert [{k:str(v) if v is not None else '' for k,v in r.items()} for r in spans(a)]==read(a/'预算核对.csv')
    for n in ('补测','复测-graded'):
        detail=read(a/n/'时间.csv')
        tests2=read(a/n/'补测.csv')
        assert len(detail)==3136 and len(tests2)==8
        for w,x in enumerate(tests2):
            data=[r for r in detail if int(r['window'])==w and r['scored']=='1']
            assert len(data)==384 and sum(int(r['late']) for r in data)==int(x['late'])
            assert int(x['slack'])==min(int(r['slack_ns']) for r in data)
            assert int(x['crops'])==int(x['changes'])==0
    info=load(a/'回读.json')
    inventory=load(a/'备份目录.json')
    assert sha(a/'巡检.sqlite3')==info['sqlite_sha256'] and sha(a/'备份目录.sqlite3')==inventory['sha256']
    assert info['restored_trees']==63 and info['rebuilt_pages']==46 and inventory['batches']==76 and not inventory['remote_uploaded']
    root=Path(info['local_receipt']).parents[3]/ROOT
    assert len(check(root))+1==info['new_paths']
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
        assert db.execute('SELECT count(*),sum(old_late),sum(late),sum(changes) FROM ahead_clock').fetchone()==(8074,3,1,0)
        assert db.execute('SELECT count(*),sum(revoked),sum(qualified) FROM ahead_map').fetchone()==(32,32,stats['ahead']['qualified'])
        assert db.execute("SELECT count(*) FROM ahead_motion WHERE status='aborted'").fetchone()==(24,)
    return dict(tests=tests,new=new,groups=groups,late=1,fast=stats['ahead']['qualified'],confirmed=stats['ahead']['visits'],
        queues=dict(Counter(r['state'] for r in jobs)),results=stats,files=info['files'],csv=info['csv_rows'],device=False)
if __name__=='__main__':
    report=verify()
    if (a/'summary.json').exists():assert load(a/'summary.json')==report
    print(json.dumps(report,ensure_ascii=False,indent=2))
