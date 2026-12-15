"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_hipphase.source import HERE as a,OLD as PARENT,PIN,sha
from s2r_hipphase.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1532,78)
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

from s2r_hipphase import source,catalog,patrol,buildings,transfer
from s2r_hipphase.source import read
from collections import Counter
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(83,1706,174)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert sha(Path(name))==digest,name
    assert json.loads(json.dumps(transfer.signature()))==load(a/'复演/方案.json')
    assert patrol.stamp()==load(a/'巡检/计划.json')==load(a/'新场/计划.json')['base']
    assert load(a/'新场/计划.json')['program']==sha(Path(buildings.__file__))
    for name,expected in [('重算全部','全部动作和巡检评估重算一致'),('复现','九份输入、180 组预测与记录一致')]:
        assert (a/(name+'.log')).read_text().splitlines()[-1]==expected
    assert (a/'完整浏览.log').read_text().splitlines()==['1280 272 24','390 272 24']
    for p,n in [('自动',6),('新派单',2)]:
        rows=load(a/p/'派单结果.json')
        assert len(rows)==n and all(r['same'] for r in rows)
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==70 and r['rebuilt_pages']==54 and r['files']==r['restored_paths']==240857
    assert r['new_paths']==1327 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'巡检与步态.html')
    assert render(a)==(a/'巡检与步态.html').read_text()
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==83 and not index['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(r['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s:db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']==5330162
        for tag,n in dict(jobs=204,new_jobs=68,record=204,all_jobs=272,axes=3264,new_axes=1088,
           clock=180,joints=22800,action=1200,lateral=20,cycles=192,guard=17,sweep=13600).items():
            assert scalar('select count(*) from hipphase_'+tag)==n,tag
        assert scalar('select count(distinct shape) from hipphase_all_jobs')==68
        assert scalar('select sum(verified) from hipphase_all_jobs')==272
        assert scalar('select sum(wrong) from hipphase_sweep')==680
    jobs=read(a/'评估/工单.csv')+read(a/'新场评估/工单.csv')
    results=Counter(x['outcome'] for x in jobs)
    assert results==dict(complete=196,returned=5,stale=68,isolated=3)
    assert all(x['verified']==x['settled']=='1' and x['contact']==x['invalid']=='0' and float(x['lower_m'])>0 for x in jobs)
    assert all((x['outcome']=='complete')==(x['visits']=='3') for x in jobs)
    for x in jobs:
        folder=a/('新场' if x['site'].startswith('H') else '巡检')/x['arm']/(x['site']+'_'+x['mode'])
        for path,k in [('trace.npz','trace'),('log.json','events'),('receipts.json','delivery_sha'),('sign.npz','sign_sha')]:
            assert sha(folder/path)==x[k]
    for row in read(a/'分析/时钟.csv'):
        assert sha(a/'复演'/row['record']/(row['arm']+'.npz'))==row['file']
    m={x['arm']:x for x in read(a/'分析/分组.csv') if x['cohort']=='lateral' and x['phase']=='run'}
    assert len(m)==20 and float(m['both_age']['hip'])<float(m['m00']['hip'])<float(m['teacher']['hip'])
    assert all(m[x]['flagged']=='0' for x in ('m00','both_age','state_age','imu_age'))
    guard={x['case']:x for x in read(a.parent/'guard/正式/条件汇总.csv')}
    for k in ('late','hidden','blind','joint_miss','narrow'):
        assert guard[k]['base_wrong']=='34' and int(guard[k]['wrong'])==(0 if k in ('late','hidden') else 34)
    return dict(units=units,missions=len(jobs),base_families=33,new_types=6,new_layouts=34,distinct_layouts=68,**results,
        archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
        controls=sum(int(x['ticks']) for x in jobs),visits=sum(int(x['visits']) for x in jobs),
        frames=3*sum(int(x['readings']) for x in jobs),sweep_false_go=680,clearance_lower_m=min(float(x['lower_m']) for x in jobs),
        lateral_hip_rad={x:float(m[x]['hip']) for x in ['m00','both_age','teacher']},
        simulated_contacts=0,live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
