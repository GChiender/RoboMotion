"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_contactbias.source import HERE as a,OLD as PARENT,PIN,sha
from s2r_contactbias.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1863,87)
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

from s2r_contactbias import source,catalog,patrol,audit
from s2r_contactbias.source import read
import numpy as np
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(91,2005,142)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert sha(Path(name))==digest,name
    assert patrol.stamp()==load(a/'停车/计划.json')
    assert (a/'复现.log').read_text().splitlines()[-1]=='物理、对照、缩放全部重算一致，复核 204 次停车一致'
    assert (a/'浏览.log').read_text().splitlines()==['1280 204 600','390 204 600']
    ordered=load(a/'自动/派单结果.json')
    assert len(ordered)==4 and all(r['same'] and r['site']=='P104' for r in ordered)
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==72 and r['rebuilt_pages']==56 and r['files']==r['restored_paths']==242800
    assert r['new_paths']==1350 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'轮缘与观测.html')
    assert render(a)==(a/'轮缘与观测.html').read_text()
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==85 and not index['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(r['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s:db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']==5596018
        for tag,n in dict(jobs=136,chain=272,record=272,phase=440,track=38960,pairs=4560,tapes=5720,aligned=22880,paired=34).items():
            assert scalar('select count(*) from contactbias_'+tag)==n,tag
        counts=db.execute("select count(distinct family),count(distinct site),count(distinct trace),sum(outcome='complete') from contactbias_chain").fetchone()
        assert counts==(33,34,129,68)
        assert scalar("select sum(passed) from contactbias_screen where arm='half'")==16
        assert scalar("select count(*) from contactbias_grid where arm='half' and ms=480 and all_ok>0")==0
        assert db.execute('select sum(single<0),sum(stagger<0) from contactbias_pulse').fetchone()==(6460,3060)
        assert db.execute('select sum(single<0),sum(stagger<0) from contactbias_thin').fetchone()==(3264,1700)
        assert scalar("select count(distinct trace) from (select trace from contactbias_seeds union all select trace from contactbias_tapes)")==6404
    jobs=read(a/'复核/工单.csv')
    assert len(jobs)==136 and len({x['site'] for x in jobs})==34
    assert sha(a.parent/'vision/正式/触发时刻.csv')==sha(patrol.EVENTS)
    allstops=[];visits=0;alarms=0;total=0
    for folder,label in [('停车',None),('测距','high'),('低障','low')]:
        if label:
            pair=load(a/('自动-'+label)/'结果.json')
            assert pair['same'] and pair['total']==2 and pair['simulation_only']
            cases=read(a/folder/'工况.csv')
            stops=read(a/folder/'制动.csv')
            assert len(cases)==68 and len(stops)==34
            assert all(x['outcome']==('complete' if x['case']=='clear' else 'no_anchor') for x in cases)
        else:cases=stops=jobs
        for row in cases:
            f=audit.folder_for(a/folder,row)
            for path,k in [('trace.npz','trace'),('log.json','log'),('receipts.json','receipt'),('sign.npz','rgb')]:
                assert sha(f/path)==row[k]
            log=load(f/'log.json')
            assert not log['hardware'] and log['offline'] and log['settled']
            total+=int(log['ms'])//20+160
            if row['case']=='clear':
                assert len(log['visits'])==3 and log['receipts'][-1]['step']['skill']=='return_home'
                assert log['outcome']=='complete' and all(x['success'] for x in log['receipts'])
                assert all(sha(f/path.name)==sha(path) for path in (audit.BASE/'巡检/normal'/f.name).iterdir())
                visits+=len(log['visits'])
                alarms+=sum(x['result']=='alarm' for x in log['visits'])
        for row in stops:
            assert row['safe']==row['base_contact']==row['end_stable']==row['active']=='1'
            assert row['resume_ms']=='-1' and row['contact']=='0'
            with np.load(audit.folder_for(a/folder,row)/'trace.npz') as z:
                i=int(row['prefix']);raw=z['state']
                assert np.isclose(np.linalg.norm(raw[i:,:2]-raw[i,:2],axis=1).max()*1000,float(row['peak_mm']))
                assert z['control'][i,0]==int(row['stop_ms']) and not z['control'][i:,5:].any()
            allstops.append(row)
    assert visits==204 and len(allstops)==204
    measures=read(a/'缩放/逐窗.csv')
    stats={}
    for arm in ['gap120','half','att']:
        group=[]
        for shift in ['0','150','300','450']:
            cells=[r for r in measures if r['shift']==shift and r['arm']==arm and r['ms']=='480' and r['clip'] in ('左横移_003','左横移_005','右横移_001','右横移_002')]
            mean=float(np.sqrt(np.mean([np.mean([float(x['hip'])**2 for x in cells if x['clip']==c]) for c in sorted({x['clip'] for x in cells})])))
            ref,=[r for r in read(a/'缩放/分组.csv') if r['shift']==shift and r['cohort']=='pure' and r['arm']==arm and r['ms']=='480']
            assert abs(mean-float(ref['hip']))<1.e-12
            group.append(dict(shift=int(shift),hip=mean,over=int(ref['over']),windows=len(cells)))
        stats[arm]=group
    return dict(units=units,missions=272,completed=68,visits=visits,alarms=alarms,stops=len(allstops),sites=34,families=33,
        branches=7378,unique_traces=129,physics_runs=6860,unique_physics=6404,controls=total,
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        peak_mm=max(float(x['peak_mm']) for x in allstops),confirmed_ms=max(int(x['confirm_ms']) for x in allstops),
        lateral=stats,simulated_contacts=0,live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
