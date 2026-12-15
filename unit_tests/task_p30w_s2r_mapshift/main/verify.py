"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_mapshift.source import HERE as a,PRIOR as PARENT,PIN,sha
from s2r_mapshift.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1260,70)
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

from s2r_mapshift import source,freeze,residual,catalog
from statistics import median
from collections import Counter
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    freeze.check()
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(74,1391,131)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            key,name=line.split('  ',1)
            assert sha(Path(name))==key,name
    assert len(source.excluded())==60 and not source.excluded().intersection(r['family'] for r in source.panel())
    plan=load(a/'角差/登记.json')
    assert plan['files']=={f.name:sha(f) for f in (Path(residual.__file__),a/'角差补测.md',residual.DATA,a/'冻结.json')}
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==68 and r['rebuilt_pages']==52 and r['files']==r['restored_paths']==238809
    assert r['new_paths']==2003 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'动态复核.html')
    assert render(a)==(a/'动态复核.html').read_text()
    assert (a/'浏览.log').read_text().splitlines()==['1280 240 ok','390 240 ok']
    assert (a/'复算.log').read_text().splitlines()[-1]=='主矩阵和实录角差复算一致'
    auto=load(a/'自动/结果.json')
    assert [(x['site'],x['mode'],x['same'],x['status'],x['missing']) for x in auto]==[
       ('P101','drift',True,'complete',[]),('P101','blind',True,'no_anchor',[2,3])]
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s: db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']
        for name,n in dict(jobs=240,record=240,crosscheck=150,comparison=102,localization=60,physics=624,
             axes=3840,receipts=3546,track=104873,joints=9984,boards=600,overrun=60).items():
            assert scalar('select count(*) from shift_'+name)==n,name
        assert scalar('select count(distinct family) from shift_jobs')==30
        assert scalar('select count(*) from shift_jobs join barrier_jobs using(family)')==0
        assert scalar('select sum(verified) from shift_jobs')==240
        assert scalar('select sum(contact) from shift_jobs')==0
    data=source.read(a/'评估/工单.csv')
    stats=load(a/'评估/统计.json')
    assert len(data)==len({(r['site'],r['mode']) for r in data})==240
    assert all(r['verified']==r['matches']==r['settled']=='1' for r in data)
    for key in ('verified','visits','ticks','settled','contact','invalid','authorized'):
        assert sum(int(row[key]) for row in data)==stats[key]
    assert stats['ticks']==2236650 and stats['visits']==586 and stats['invalid']==stats['contact']==0
    outcomes=Counter(x['outcome'] for x in data)
    assert outcomes==dict(complete=173,returned=5,isolated=2,no_anchor=30,stale=30)
    groups={mode:Counter(x['outcome'] for x in data if x['mode']==mode) for mode in source.CASES}
    assert all(sum(group.values())==30 for group in groups.values())
    add=source.read(a/'角差/对照.csv')
    assert len(add)==102 and all(x['verified']=='1' and x['outcome']=='complete' for x in add)
    for x in data+add:
        if 'arm' in x:
            f=residual.folder(a/'角差',x)/(x['site']+'_jitter')
            key='ledger'
        else:
            f=a/'实跑'/(x['site']+'_'+x['mode'])
            key='events'
            if x['site']=='P101' and x['mode'] in ('drift','blind'):
                for fn in ('log.json','trace.npz','sign.npz'):
                    assert sha(f/fn)==sha(a/'自动/原始'/f.name/fn)
        assert sha(f/'trace.npz')==x['trace'] and sha(f/'log.json')==x[key]
    sensitivity={}
    for arm,n in [('front',11),('rear',3),('mean',0)]:
        rows=[x for x in add if x['arm']==arm]
        assert len(rows)==34 and sum(int(x['stops']) for x in rows)==n==sum(int(x['resumed']) for x in rows)
        sensitivity[arm]=dict(total=len(rows),stops=n)
    braking={}
    for mode,count in [('drift',4),('blind',15)]:
        rows=[x for x in source.read(a/'评估/制动.csv') if x['mode']==mode]
        motion=[x for x in source.read(a/'评估/回零后.csv') if x['mode']==mode]
        assert len(rows)==len(motion)==30 and sum(float(x['later_increase'])>.01 for x in motion)==count
        assert all(float(x['reverse_mm'])>1 and float(x['peak_desired_wheel'])==0 for x in motion)
        braking[mode]=dict(median={k:median(float(x[k]) for x in rows) for k in
          ('notice_ms','zero_ms','sustained_ms','stop_mm','from_trigger_ms','from_trigger_mm')},
          peak_reverse_mm=max(float(x['reverse_mm']) for x in motion),speed_increase_gt_0_01=count)
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==81 and not index['remote_uploaded']
    return dict(units=units,physical=len(data),classes=30,sites=30,scenarios=8,groups=groups,results=outcomes,
        smallest_envelope_m=min(float(x['lower_m']) for x in data),braking=braking,sensitivity=sensitivity,
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        controls=stats['ticks'],frames=stats['scans'],live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
