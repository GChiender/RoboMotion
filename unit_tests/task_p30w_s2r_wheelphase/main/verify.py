"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_wheelphase.source import HERE as a,OLD as PARENT,PIN,sha
from s2r_wheelphase.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1706,83)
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

from s2r_wheelphase import source,catalog,patrol,audit
from s2r_wheelphase.source import read
import numpy as np
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(87,1863,157)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert sha(Path(name))==digest,name
    assert patrol.stamp()==load(a/'停车/计划.json')
    assert (a/'复现.log').read_text().splitlines()[-1]=='物理、延伸、轮时差、对照、复核全部重算一致'
    assert (a/'浏览.log').read_text().splitlines()==['1280 136 250','390 136 250']
    ordered=load(a/'自动/派单结果.json')
    assert len(ordered)==4 and all(r['same'] and r['site']=='P104' for r in ordered)
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==71 and r['rebuilt_pages']==55 and r['files']==r['restored_paths']==241450
    assert r['new_paths']==593 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'支撑与停车.html')
    assert render(a)==(a/'支撑与停车.html').read_text()
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==84 and not index['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(r['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s:db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']==5445585
        for tag,n in dict(jobs=136,record=136,chain=136,track=39082,pairs=10692,seeds=5346,long=3420,paired=3420,delay=3420,
            vision=714,arrival=136,edges=768,zero=136,comparison=297).items():
            assert scalar('select count(*) from wheelphase_'+tag)==n,tag
        assert scalar('select sum(stops) from wheelphase_guard')==578
        assert scalar('select sum(false_one) from wheelphase_guard')==102
        assert scalar('select sum(false_three) from wheelphase_guard')==68
        assert scalar('select sum(restarts) from wheelphase_guard')==0
    jobs=read(a/'复核/工单.csv')
    assert all(x['safe']==x['base_contact']==x['end_stable']=='1' and x['resume_ms']=='-1' and x['contact']=='0' for x in jobs)
    assert all(x['world_ms']=='20' and x['delay_ms']=='39' for x in jobs)
    assert len({x['site'] for x in jobs})==34
    cells={}
    for x in jobs:
        folder=audit.folder_for(a/'停车',x)
        for path,k in [('trace.npz','trace'),('log.json','log'),('receipts.json','receipt'),('sign.npz','rgb')]:
            assert sha(folder/path)==x[k]
        with np.load(folder/'trace.npz') as z:
            i=int(x['prefix'])
            raw=z['state']
            assert np.isclose(np.linalg.norm(raw[i:,:2]-raw[i,:2],axis=1).max()*1000,float(x['peak_mm']))
            assert z['control'][i,0]==int(x['stop_ms']) and not z['control'][i:,5:].any()
        cells[x['site'],x['case']]=x
    for site in set(x['site'] for x in jobs):
        assert cells[site,'moving']['trace']==cells[site,'occlusion']['trace']
    raw=read(a/'物理/逐窗.csv')
    result={}
    for key in ('four','gap120'):
        selected=[x for x in raw if x['arm']==key and x['grid']=='0' and x['ms']=='120' and x['clip'] in ('左横移_003','左横移_005','右横移_001','右横移_002')]
        assert len(selected)==90
        by={c:[] for c in set(x['clip'] for x in selected)}
        for x in selected:by[x['clip']].append(float(x['hip'])**2)
        computed=np.mean([np.mean(y) for y in by.values()])**.5
        m,=[x for x in read(a/'对照/分组.csv') if x['kind']=='seed' and x['condition']=='0' and x['arm']==key and x['cohort']=='pure' and x['ms']=='120']
        assert abs(float(m['hip'])-computed)<1.e-12
        result[key]=dict(hip=float(computed),wheel=float(m['wheel']),gyro=float(m['gyro']),tilt=float(m['tilt']),over=int(m['over']))
    assert result['gap120']['over']==45 and result['four']['over']==66
    assert all(x['pass_screen']=='1' for x in read(a/'对照/筛查.csv') if x['arm']=='gap120')
    return dict(units=units,missions=len(jobs),sites=34,branches=714,missed=136,physics_runs=6486,
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        controls=sum(int(x['elapsed_ms'])//20+160 for x in jobs),prefix_steps=sum(int(x['prefix']) for x in jobs),
        peak_mm=max(float(x['peak_mm']) for x in jobs),confirmed_ms=max(int(x['confirm_ms']) for x in jobs),
        lateral=result,simulated_contacts=0,live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
