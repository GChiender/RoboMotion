"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_continuum.clock import HERE as a,PREVIOUS,PIN,PLAN
from s2r_continuum.view import render
from s2r_linkbudget.order import read,sha
from s2r_linkbudget.budget import WARM,CALL,TTL,MS
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','gpu_reg','regnew']:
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
    assert (sum(rows.values())-new,new,len(rows))==(4992,140,357)
    return sum(rows.values()),new,len(rows)

def verify():
    from s2r_continuum import clock,trial
    from s2r_continuum.catalog import ROOT
    from s2r_frontier.bundle import check
    tests,new,groups=suites()
    assert sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    stats={}
    for arm in ('fresh','edge','over'):
        ticks=clock.trace(arm)
        t=trial.expiration(list(trial.schedule(arm).values()))
        assert len(ticks)==8074 and (t==184000 if arm=='over' else t==539460 if arm=='edge' else t is None)
        d=read(a/('评估'+arm)/'执行.csv')
        assert len({r['shape_sha256'] for r in d})==len(d)==32
        assert len(read(a/('评估'+arm)/'横穿.csv'))==32
        for r in d:
            assert r['axes']=='16' and r['extrapolated']=='0'
            assert r['expected_ms']==('' if t is None else str(t)) and int(r['checked'])==int(r['measured'])
            if arm=='over':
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
    assert len(slots)==300 and len(jobs)==40 and any(int(r['ready']) for r in slots) and max(int(r['ready']) for r in slots)==1
    for r in jobs:
        f=a/'调度'/(r['name']+'.json')
        assert sha(f)==r['digest']
        out=load(f)
        assert not out['authorized'] and not out['device'] and out['simulation'] and not out['live_provider']
        assert out['coordinator']=='LangGraph' and out['model_calls']=='scripted'
        assert [x['site'] for x in out['results']]+out['pending']==out['planned']
        assert len(out['events'])==2*len(out['results']) and out['events'][-1]['action']==r['state']
        if out['state']=='COMPLETED':assert not out['pending'] and not out['unfinished']
    pre=load(a/'单图预检.json')
    auto=load(a/'自动预检.json')
    assert pre['state']=='PROPOSED' and pre['order']==auto['planned'] and pre==auto['budget']
    assert pre['duration_ms']<=pre['measured_ms'] and pre['late']==0
    assert auto['fresh'] and auto['state']=='COMPLETED' and not auto['authorized'] and not auto['device']
    receipt=load(a/'自动/receipt.json')
    assert auto==dict(receipt,budget=pre) and receipt['events']==[json.loads(s) for s in (a/'自动/events.jsonl').read_text().splitlines()]
    assert len(auto['results'])==1 and auto['results'][0]['approved']==3 and not auto['results'][0]['unconfirmed']
    pre=load(a/'长测预检.json')
    assert pre['state']=='REVIEW' and not pre['order'] and 'coverage' in pre['reasons'] and 'requires_continuous_runner' in pre['reasons']
    assert len(load(a/'预排.json')['order'])==7
    ref=load(a/'边界回看.json')
    assert ref['pending']==['V703'] and ref['unfinished']==[2,3] and ref['state']=='REVIEW'
    assert ref['results'][0]['unconfirmed']==[2] and ref['results'][0]['not_taken']==[3]
    assert (a/'连续时钟.html').read_text()==render(a)
    d=read(a/'边界.csv')
    assert len(d)==32 and all(r['fault']=='184000' and r['revoked']=='1' and r['normal']=='complete'
        and int(r['after'])-int(r['before'])==1 and int(r['approved'])+int(r['pending'])+int(r['not_taken'])==3 for r in d)
    for field,expected in [('approved',35),('pending',1),('not_taken',60)]:
        assert sum(int(r[field]) for r in d)==expected
    short=read(a/'处理/逐对.csv')
    long=read(a/'延长/逐对.csv')
    assert len(short)==8074 and len(long)==13456 and sum(int(r['old_late']) for r in short)==1
    assert min(int(r['slack_ns']) for r in short)==3208577 and not any(int(r['phases_late']) for r in short)
    for ticks in (short,long[:8074]):
        assert not any(int(t[k]) for t in ticks for k in ('changes','flags','diff_crop'))
    for t in long[8074:]:assert not any(t[k] for k in ('changes','flags','diff_crop'))
    assert all(t['seq']==str(i+7) and t['measure_seq']==str((4473+i)%5301) for i,t in enumerate(long))
    from s2r_continuum.report import text
    assert text()==(a/'巡检对照.md').read_text()
    pairs=read(a/'跨版.csv')
    assert len(pairs)==32 and all(r['same_photos']=='3' and int(r['observations_changed'])>0 for r in pairs)
    for k in ['command','mit','plant']:
        assert {r['site']:int(r['delta_ms']) for r in pairs if int(r[k+'_changed'])}=={'V723':-1800,'V725':2200}
    cycle=read(a/'循环/小计.csv')
    assert [int(r['pairs']) for r in cycle]==[2773,5382] and len(read(a/'循环/同图.csv'))==8155
    assert all(r['pairs']==r['both_terminal'] and r['flags']==r['crops']==r['comparable_history']=='0' for r in cycle)
    assert [int(r['both_detail']) for r in cycle]==[193,241]
    trip=load(a/'长队核对/summary.json')
    for source,folder,out in [('处理','连续','联合核对'),('延长','长队','长队核对')]:
        ack=load(a/folder/'receipt.json')
        v=load(a/out/'summary.json')
        assert v['source']==sha(a/source/'逐对.csv')==ack['source_sha256']==sha(a/folder/'clock.csv')
        assert not ack['authorized'] and not ack['device'] and ack['simulation'] and not ack['transit']
        assert ack['state']==v['state'] and len(ack['results'])==v['maps']
        assert sum(int(item['approved']) for item in ack['results'])==v['confirmed']
        assert ack['pending']==v['pending'] and ack['unfinished']==v['unfinished']
        assert [json.loads(s) for s in (a/folder/'events.jsonl').read_text().splitlines()]==ack['events']
        assert all(sha(next((a/folder/r['site']).rglob('trace.npz')))==r['trace'] for r in ack['results'])
        if v['state']=='COMPLETED':assert v['confirmed']==6 and not v['pending'] and not v['unfinished'] and v['fault_ms'] is None
        else:assert v['state']=='REVIEW' and v['fault_ms']==v['first_expiry_ms'] and v['reason']=='image_deadline'
    assert len(read(a/'长队核对/全轴.csv'))==16*trip['maps']
    assert load(a/'联合核对/summary.json')['fault_ms']==540280
    assert load(a.parent/'runclock/正式/summary.json')['fault_ms']==539460
    assert len(read(a.parent/'brake/正式/回放.csv'))==91
    assert len(read(a.parent/'yawcam/正式/图像.csv'))==130
    info=load(a/'回读.json')
    inventory=load(a/'备份目录.json')
    assert sha(a/'巡检.sqlite3')==info['sqlite_sha256'] and sha(a/'备份目录.sqlite3')==inventory['sha256']
    assert info['restored_trees']==64 and info['rebuilt_pages']==47 and inventory['batches']==77 and not inventory['remote_uploaded']
    root=Path(info['local_receipt']).parents[3]/ROOT
    assert len(check(root))+1==info['new_paths'] and info['with_queues']==101+trip['maps']
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
        assert db.execute('SELECT count(*),sum(old_late),sum(late),sum(changes) FROM series_clock').fetchone()==(8074,1,0,0)
        assert db.execute('SELECT count(*),sum(revoked),sum(qualified) FROM series_map').fetchone()==(32,32,stats['fresh']['qualified'])
        assert db.execute("SELECT count(*) FROM series_motion WHERE status='aborted'").fetchone()==(8,)
        assert db.execute("SELECT count(*),count(earlier_ns),sum(late) FROM series_relay").fetchone()==(13456,8074,sum(int(r['late']) for r in long))
    return dict(tests=tests,new=new,groups=groups,late=0,fast=stats['fresh']['qualified'],confirmed=stats['fresh']['visits'],
        long_late=sum(int(r['late']) for r in long),relay=trip['state'],stations=trip['confirmed'],ready=[int(r['minutes']) for r in slots if int(r['ready'])],
        queues=dict(Counter(r['state'] for r in jobs)),results=stats,files=info['files'],csv=info['csv_rows'],device=False)
if __name__=='__main__':
    report=verify()
    if (a/'summary.json').exists():assert load(a/'summary.json')==report
    print(json.dumps(report,ensure_ascii=False,indent=2))
