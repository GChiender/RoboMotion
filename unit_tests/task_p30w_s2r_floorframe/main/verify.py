"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_floorframe.source import HERE as a,OLD as PARENT,PIN,sha
from s2r_floorframe.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(2005,91)
    rows={}
    for source in ['prev0','prev1','current']:
        lines=(a/(source+'.log')).read_text().splitlines()
        assert len(lines)%4==0 and lines
        for i in range(0,len(lines),4):
            name,d=lines[i].split()
            path=Path(d);report=load(path/'run.json')
            raw=(path/'stderr.log').read_text().splitlines()
            assert name not in rows and raw[-1]=='OK' and report['returncode']==0 and report['phase']=='regression'
            assert raw[-3].split()[1]==lines[i+1].split()[1] and not any(' ... skipped ' in x for x in raw)
            rows[name]=int(raw[-3].split()[1])
    assert set(rows)==set((a/'suites.txt').read_text().splitlines())
    return dict(parent_previous=old["tests"],tests=sum(rows.values()),groups=len(rows),new=sum(n for k,n in rows.items() if k.startswith(a.parent.name+'/')))

from s2r_floorframe import source,catalog,patrol,recheck
from s2r_floorframe.source import read
import numpy as np
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(95,2136,131)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert sha(Path(name))==digest,name
    assert patrol.stamp()==load(a/'巡检/方案.json')
    assert (a/'复现.log').read_text().splitlines()[-1]=='物理、早场、指令、对照逐字节复现，停车与完巡 204 单核对一致'
    assert (a/'浏览.log').read_text().splitlines()==['1280 170 840','390 170 840']
    ordered=load(a/'自动/派单结果.json')
    assert ordered['count']==6 and ordered['same'] and load(a/'正常/派单结果.json')['same']
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==73 and r['rebuilt_pages']==57 and r['files']==r['restored_paths']==242800+r['new_paths']
    assert r['new_paths']>900 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'坡度与遮挡.html')
    assert render(a)==(a/'坡度与遮挡.html').read_text()
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==86 and not index['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(r['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s:db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']>5596018
        for tag,n in dict(jobs=204,chain=204,scan=223602,stops=170,fault=170,pairs=21120,seeds=5280,
                          early=5634,tapes=1476,aligned=21120,intervention=12,twindows=13056,mode=204,rays=48960,edges=288).items():
            assert scalar('select count(*) from floorframe_'+tag)==n,tag
        assert db.execute("select count(distinct family),count(distinct site),count(distinct trace),sum(outcome='complete') from floorframe_chain").fetchone()==(33,34,68,34)
        assert scalar("select count(*) from floorframe_fault where reason='uncertain' and blind=1 and lost=121")==68
        assert scalar("select count(*) from floorframe_fault where reason='stale' and delivered-sensor_ms=100")==34
        assert scalar("select count(*) from floorframe_fault where reason='occupied' and occupied=1")==68
        assert scalar("select count(*) from floorframe_intervention where ms=480 and measured_mit_hip<simulated_mit_hip and measured_mit_wheel<simulated_mit_wheel")==4
        assert scalar("select count(*) from floorframe_edges where status='estimated' and event in ('B01','B02','B03','B04','B05')")==12
        assert scalar('select count(*) from floorframe_jobs where hazard=1')==136
    for part in ('工单.csv','制动.csv','扫描.csv'):
        assert sha(a/'初验'/part)==sha(a/'巡检'/part)
    jobs=read(a/'巡检/工单.csv')
    stops=read(a/'巡检/制动.csv')
    idx={(r['site'],r['case']):r for r in stops}
    total=visits=alarms=0
    for job in jobs:
        path=patrol.audit.folder_for(a/'巡检',job)
        for f,k in [('trace.npz','trace'),('log.json','log'),('receipts.json','receipt'),('sign.npz','rgb')]:
            assert sha(path/f)==job[k]
        log=load(path/'log.json')
        assert log['settled'] and not log['hardware'] and log['offline']
        total+=int(log['ms'])//20+160
        if job['case']=='clear':
            assert len(log['visits'])==3 and log['receipts'][-1]['step']['skill']=='return_home'
            assert log['outcome']=='complete' and all(x['success'] for x in log['receipts'])
            assert all(sha(path/f.name)==sha(f) for f in (patrol.BASE/'巡检/normal'/path.name).iterdir())
            visits+=len(log['visits'])
            alarms+=sum(x['result']=='alarm' for x in log['visits'])
            continue
        z=idx[job['site'],job['case']]
        assert z['end_stable']==z['safe']==z['active']=='1' and z['contact']=='0' and z['resume_ms']=='-1'
        assert z['base_contact']==job['hazard'] and job['reason']==z['reason'] and job['stop_ms']==z['stop_ms']
        assert log['events'][-1]['status']=='CANCELLED'
        with np.load(path/'trace.npz') as sample:
            i=int(z['prefix']);x=sample['state'];c=sample['control']
            assert np.isclose(np.linalg.norm(x[i:,:2]-x[i,:2],axis=1).max()*1000,float(z['peak_mm']))
            assert c[i,0]==int(z['stop_ms']) and not c[i:,5:].any()
    assert visits==102
    roll=load(a/'同起点/方案.json')
    assert max(roll['last_observation'].values())<roll['first_ns'] and roll['trace']==load(a/'指令/方案.json')['trace']
    events=[r for r in read(a/'指令/模式.csv') if r['method']=='policy']
    assert len(events)==4 and all(x['segments']=='1' and x['extra']=='0' for x in events)
    error=max(abs(float(r[n])) for r in events for n in ['enter_ms','exit_ms'])
    assert error<1.33
    stats=[e for e in read(a/'对照/分组.csv') if e['window'] in ('CD','walk') and e['cohort']=='pure'
        and e['arm'] in ('mix','half','mix55') and e['shift']=='0' and e['ms']=='480']
    assert len(stats)==6 and all(e['all_ok']=='0' for e in stats)
    return dict(units=units,missions=204,completed=34,visits=visits,alarms=alarms,stops=170,hazards=136,clear_refusals=34,sites=34,
        families=33,unique_traces=68,physics_runs=6756,controls=total,policy_ms=roll['samples']*.5,switch_max_ms=error,
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        peak_mm=max(float(x['peak_mm']) for x in stops),confirmed_ms=max(int(x['confirm_ms']) for x in stops),
        lateral=stats,simulated_contacts=0,live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
