"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_split.clock import HERE as a,PREVIOUS,PIN,PLAN
from s2r_split.view import render
from s2r_linkbudget.order import read,sha
from s2r_linkbudget.budget import WARM,CALL,TTL,MS
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','final_tests']:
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
    assert (sum(rows.values())-new,new,len(rows))==(4767,85,348)
    return sum(rows.values()),new,len(rows)

def verify():
    from s2r_split import clock,trial
    from s2r_split.catalog import ROOT
    from s2r_frontier.bundle import check
    tests,new,groups=suites()
    assert sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    stats={}
    for arm,t in [('point',185400),('area',185400)]:
        ticks=clock.trace(arm)
        assert len(ticks)==8074 and trial.expiration(list(trial.schedule(arm).values()))==t
        d=read(a/('评估'+arm)/'执行.csv')
        assert len({r['shape_sha256'] for r in d})==len(d)==32
        for r in d:
            assert r['axes']=='16' and r['extrapolated']=='0'
            assert int(r['expected_ms'])==t and int(r['checked'])==int(r['measured'])
            assert r['revoked']=='1' and r['qualified']==r['complete']=='0'
            assert int(r['fault_ms'])==(16400 if arm=='point' and r['site']=='V724' else t)
        stats[arm]=dict(reasons=dict(Counter(x['reason'] for x in d)),**{
            k:sum(int(r[k]) for r in d) for k in ['qualified','visits','pending_capture','checked','cross_covered','revoked']},
            **{k:max(float(r[k]) for r in d) for k in ['travel_mm','quiet_ms','zero_ms','yaw_deg']})
    slots=read(a/'调度/排班.csv')
    jobs=read(a/'调度/摘要.csv')
    assert len(slots)==300 and len(jobs)==40 and not any(int(r['ready']) for r in slots)
    assert all(sha(a/'调度'/(r['name']+'.json'))==r['digest'] for r in jobs)
    for r in jobs:
        out=load(a/'调度'/(r['name']+'.json'))
        assert not out['authorized'] and not out['device'] and out['simulation'] and not out['live_provider']
        assert [x['site'] for x in out['results']]+out['pending']==out['planned']
    pre=load(a/'长测预检.json')
    assert pre==load(a/'自动预检.json') and pre['state']=='REVIEW' and pre['late']==3 and not pre['order']
    proof=load(a/'派单实跑.json')
    assert proof['fresh'] and proof['pending']==['V703'] and proof['results'][0]['terminal']=='image_deadline'
    assert proof['results'][0]['site']=='V702' and len(proof['results'])==1 and proof['state']=='REVIEW'
    assert (a/'相邻交接.html').read_text()==render(a)
    e=a.parent/'settle/正式'
    replay=read(e/'回放.csv')
    assert len(replay)==104 and len(read(e/'关节.csv'))==1664 and len(read(e/'转角.csv'))==8424
    for key in {x['key'] for x in replay}:
        selected=[x for x in replay if x['key']==key]
        assert len(selected)==8 and len({(r['hold'],r['start_ns'],r['end_ns'],r['measured']) for r in selected})==1
        assert {int(r['lead']) for r in selected}=={0,40,80,120,160,240,320,400}
        assert all(int(r['seed'])<=int(r['hold'])-int(r['lead'])*MS for r in selected)
    decision=load(e/'判定.json')
    assert not decision['accept'] and not decision['admitted'] and decision['baseline']==120
    assert len(read(a/'补测/明细.csv'))==2352
    chain=read(a/'补测/补测.csv')
    assert len(chain)==6 and sum(int(r['rule']) for r in chain)==4
    passes=all(not any(int(r[k]) for k in ('late','changes','crops')) for r in chain if r['rule']=='1')
    assert passes==load(a/'延续/筛查.json')['approved']==(a/'补测/整段.csv').exists()
    assert len(read(a/'到达/逐对.csv'))==8074 and len(read(a/'处理/交接.csv'))==16148
    assert len(read(a/'先到/敏感.csv'))==11
    audit=read(a/'先导评估/执行.csv')
    assert len(audit)==1 and audit[0]['site']=='V724' and audit[0]['fault_ms']=='185340'
    info=load(a/'回读.json')
    inventory=load(a/'备份目录.json')
    assert sha(a/'巡检.sqlite3')==info['sqlite_sha256'] and sha(a/'备份目录.sqlite3')==inventory['sha256']
    assert info['restored_trees']==62 and info['rebuilt_pages']==45 and inventory['batches']==75 and not inventory['remote_uploaded']
    root=Path(info['local_receipt']).parents[3]/ROOT
    assert len(check(root))+1==info['new_paths']
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
        assert db.execute('SELECT count(*),sum(old_late),sum(late),sum(changes) FROM handover_clock').fetchone()==(8074,2,3,0)
        assert db.execute('SELECT count(*),sum(revoked),sum(qualified) FROM handover_map').fetchone()==(32,32,0)
        assert db.execute("SELECT count(*) FROM handover_motion WHERE status='aborted'").fetchone()==(32,)
    return dict(tests=tests,new=new,groups=groups,late=3,cascade_extra=passes,fast=stats['area']['qualified'],confirmed=stats['area']['visits'],
        queues=dict(Counter(r['state'] for r in jobs)),results=stats,files=info['files'],csv=info['csv_rows'],device=False)
if __name__=='__main__':
    report=verify()
    if (a/'summary.json').exists():assert load(a/'summary.json')==report
    print(json.dumps(report,ensure_ascii=False,indent=2))
