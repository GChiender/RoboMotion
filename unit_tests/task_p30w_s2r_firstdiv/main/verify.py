"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_firstdiv.source import HERE as a,OLD as PARENT,PIN,sha
from s2r_firstdiv.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(2136,95)
    rows={}
    for source in ['prev0','current']:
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
from s2r_firstdiv import source,catalog,red_patrol
from s2r_firstdiv.source import read
from s2r_firstdiv.agent import SRC
import numpy as np
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(99,2273,137),units
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert sha(Path(name))==digest,name
    assert (a/'复现.log').read_text().splitlines()[-1]=='逐字节复算一致 观测,共时,记忆,闭环,二拍,跨段,余量 巡检复核通过'
    assert (a/'浏览.log').read_text().splitlines()==['1280 272 288 16 9','390 272 288 16 9']
    for k,site,n in [('自动','P74',8),('净空','P75',1)]:
        event=load(a/k/'派单结果.json')
        assert event['site']==site and event['count']==n and event['same'] and event['simulation_only']
        assert event['records']==read(a/k/'正式/工单.csv')
    assert render(a)==(a/'首帧与冗余.html').read_text()
    inspection=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==inspection
    assert inspection['restored_trees']==74 and inspection['rebuilt_pages']==58
    assert inspection['new_paths']==1841 and inspection['restored_paths']==243784+inspection['new_paths']
    assert inspection['files']==245625 and not inspection['remote_uploaded']
    assert inspection['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert inspection['sqlite_sha256']==sha(a/'巡检.sqlite3') and inspection['view_sha256']==sha(a/'首帧与冗余.html')
    inventory=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==inventory['sha256'] and inventory['batches']==87 and not inventory['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(inspection['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        one=lambda sql:db.execute(sql).fetchone()
        assert one('pragma integrity_check')==('ok',)
        assert one('select count(*) from files')[0]==inspection['files']
        assert one('select sum(rows) from sources')[0]==inspection['csv_rows']==6025531
        assert one('select sum(prior),sum(period),count(*),min(mit-cut) from firstdiv_conditions')==(860,1115,1125,672613)
        assert one('select count(*) from firstdiv_conditions where joint>=cut or imu>=cut or previous>=cut')==(0,)
        assert one('select sum(hit),count(*) from firstdiv_warmup where mask=31')==(1215,1225)
        assert one('select count(*) from firstdiv_swap where hits=5 and shift=-1 and stream="joint"')==(2,)
        assert one('select count(*),sum(exact) from firstdiv_running where ms=0')==(8,8)
        assert one('select count(*),sum(exact) from firstdiv_running where ms=20')==(8,0)
        assert one("select count(*),sum(all_ok) from firstdiv_motion where arm='sampled' and ms=480")==(4,0)
        assert one('select count(*),sum(hit) from firstdiv_factor where mask=31')==(4,4)
        assert one('select count(*) from firstdiv_controls')==(16,)
        assert one('select count(*),count(distinct trace),count(distinct family),count(distinct site),sum(frames),sum(hazard),sum(outcome="complete") from firstdiv_chain')==(272,68,33,34,328212,170,68)
        assert one('select count(*),sum(contact),sum(safe),sum(resume_ms=-1),max(world_ms),max(zero_ms),max(final_ms) from firstdiv_stops')==(204,0,204,204,120,180,1360)
        assert one('select count(*) from firstdiv_recovery where "case"="single_clear" and original="no_anchor" and outcome="complete"')==(34,)
        assert one('select sum(release) from firstdiv_stress where condition="silent_common"')==(34,)
        assert one('select sum(visible),sum(scheduled),sum(count_phase),sum(mode_different) from firstdiv_segments')[2:]==(0,0)
    # Verify history, exact input order and triggered policy outputs from raw columns.
    attempts=read(a/'余量/逐拍.csv')
    groups=read(a/'跨段/逐拍.csv')
    src={(r['clip'],r['n']):r for r in groups if r['method']=='teacher' and r['rule']=='guard'}
    assert len(src)==1125
    sampled={(r['clip'],r['n']):r for r in attempts if r['guard']=='1450'}
    assert src.keys()==sampled.keys()
    for key,row in sampled.items():
        assert all(row[f]==src[key][f] for f in ('joint','imu','hip','wheel','hit','mit','cut'))
    for r in read(a/'闭环/切入.csv'):
        assert max(int(r[k]) for k in ['imu','tx','joint'])<int(r['cut'])<int(r['earliest_real'])
    assert sha(a/'二拍/轨迹.csv')==sha(a/'二拍对照/轨迹.csv')
    def sig(path):
        return {(r['clip'],r['origin'],r['arm']):r['trace'] for r in read(path/'轨迹.csv')}
    before=sig(a/'边界反例');now=sig(a/'闭环')
    changed={k for k in before if before[k]!=now[k]}
    assert changed=={(n,'causal',k) for n in ['B04','B05'] for k in ['continuous','sensors','teacher']},changed
    baseline=load(PARENT/'指令/方案.json')
    assert baseline['trace']==load(a/'观测/来源.json')['trace']
    controls=visits=alarms=0
    assert red_patrol.stamp('all','all')==load(SRC/'实跑/方案.json')
    for job in read(SRC/'正式/工单.csv'):
        base=red_patrol.patrol.audit.folder_for(SRC/'实跑',job)
        for f,k in [('trace.npz','trace'),('log.json','log'),('receipts.json','receipt'),('sign.npz','rgb'),('rays.npz','tape')]:
            assert sha(base/f)==job[k]
        log=load(base/'log.json')
        assert log['settled'] and not log['hardware'] and log['offline']
        with np.load(base/'trace.npz',allow_pickle=False) as data:controls+=len(data['control'])
        if job['case'] in ('clear','single_clear'):
            assert job['outcome']=='complete' and len(log['visits'])==3 and log['receipts'][-1]['step']['skill']=='return_home'
            assert all(x['success'] for x in log['receipts'])
            visits+=len(log['visits'])
            alarms+=sum(z['result']=='alarm' for z in log['visits'])
        else:
            assert log['events'][-1]['status']=='CANCELLED'
            assert (job['reason']=='occupied')==(job['case'] in ['low','single_low','split_low'])
    assert visits==204
    summary=load(SRC/'正式/汇总.json')
    factors=read(a/'二拍/通道.csv')
    effect={str(k):{f:float(np.mean([float(r[f])**2 for r in factors if int(r['mask'])==k])**.5) for f in ('hip','leg8','wheel')} for k in (0,1,2,4,8,16,31)}
    return dict(units=units,archive=dict(files=inspection['files'],csv_rows=inspection['csv_rows'],version=inspection['version'],batches=inventory['batches'],remote=False),
        sites=34,families=33,missions=272,scans=summary['scans'],completed=68,hazards=170,stops=204,clear_refusals=34,unique_traces=68,
        visits=visits,alarms=alarms,controls=controls,physical_contacts=0,failed_common_replay=34,
        segments=9,guard_us=2000,prior_hits=860,guard_hits=1115,walk_updates=1125,first_switch_hits=8,next_hits=0,
        paired=read(a/'余量/区间.csv'),effects=effect,independent_field_passes=0,live_agent=False,hardware=False)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
