"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_obstruction.source import HERE as a,PRIOR as PARENT,PIN,sha
from s2r_obstruction.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1168,66)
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

from s2r_obstruction import source,lock,extend,settle,catalog
from statistics import median
from collections import Counter
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(70,1260,92)
    assert load(a/'冻结.json')==lock.freeze()
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            key,name=line.split('  ',1)
            assert sha(Path(name))==key
    assert load(a/'延长/设计.json')['code']==load(a/'扩展/设计.json')['code']==sha(Path(settle.__file__))
    assert len(extend.extra(source.load()))==146
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==67 and r['files']==236806 and r['new_paths']==2328 and not r['remote_uploaded']
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'受阻巡检.html')
    assert render(a)==(a/'受阻巡检.html').read_text()
    assert (a/'浏览.log').read_text().splitlines()==['1280 540 ok','390 540 ok']
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==80 and not index['remote_uploaded']
    assert (a/'再算.log').read_text().splitlines()[-1]=='逐表复核一致'
    auto=load(a/'自动/results.json')
    assert len(auto)==1 and auto[0]['site']=='P72' and auto[0]['exact'] and auto[0]['home'] and not auto[0]['unvisited']
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s: db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']
        assert scalar('select count(*) from barrier_pairs')==180
        assert scalar('select count(distinct family) from barrier_pairs')==30
        assert scalar('select count(*) from barrier_pairs where restored<0 or learned<0')==0
        assert scalar('select sum(strict) from barrier_jobs')==525
        assert scalar('select sum(contact) from barrier_jobs')==0
        assert scalar('select count(*) from barrier_record')==540
        assert scalar('select count(*) from barrier_axes')==8640
        assert scalar('select count(*) from barrier_receipts')==4830
        assert scalar('select count(*) from barrier_track')==123217
    data=source.read(a/'评估/工单.csv')
    assert len(data)==len({(r['site'],r['mode'],r['arm']) for r in data})==540
    groups={}
    for key,count in [('baseline',170),('policy',175),('wait',180)]:
        cases=[r for r in data if r['arm']==key]
        assert len(cases)==180 and all(r['strict']==r['matched'] for r in cases)
        assert sum(int(r['strict']) for r in cases)==count
        groups[key]=dict(matched=count,visits=sum(int(r['visits']) for r in cases),
            results=Counter(r['outcome'] for r in cases),min_bound_m=min(float(r['lower_m']) for r in cases),
            max_home_m=max(float(r['home_m']) for r in cases if r['outcome'] in ('complete','returned')))
    for x in data:
        f=a/x['folder']
        assert sha(f/'trace.npz')==x['digest'] and sha(f/'log.json')==x['ledger']
        if x['site']=='P72' and x['mode']=='detour' and x['arm']=='wait':
            for fn in ('log.json','trace.npz','sign.npz'):
                assert sha(f/fn)==sha(a/'自动/policy/P72_detour'/fn)
    p,w=({x['site']:float(x['seconds']) for x in data if x['mode']=='normal' and x['arm']==arm and x['matched']=='1'} for arm in ('policy','wait'))
    assert len(p)==29 and len(w)==30
    return dict(units=units,physical=540,classes=30,sites=30,scenarios=6,arms=groups,
        paired_normal=len(p),median_extra_seconds=round(median(w[s]-p[s] for s in p),3),
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        controls=sum(int(x['ticks']) for x in data),frames=sum(int(x['signals']) for x in data),
        live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
