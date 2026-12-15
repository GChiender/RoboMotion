"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_foresight'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def suites():
    lines=(a/'regression-verified.log').read_text().splitlines()
    cases={}
    for i in range(0,len(lines),4):
        label,d=lines[i].split()
        path=Path(d)
        meta=load(path/'run.json')
        rows=(path/'stderr.log').read_text().splitlines()
        assert rows[-1]=='OK' and meta['phase']=='regression' and meta['returncode']==0
        assert label not in cases and rows[-3].split()[1]==lines[i+1].split()[1]
        cases[label]=int(rows[-3].split()[1])
    assert list(cases)==(a/'suites.txt').read_text().splitlines()
    assert len(cases)==267 and sum(list(cases.values())[:261])==3543
    for group in ["phase","contact","panel","localize","arrival"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_foresight/'+group]>0
    return cases


def local():
    from s2r_foresight import run,agent,approach,atlas,rooms,fleet
    import tempfile
    assert __debug__ and a==rooms.HERE
    for f in ['phase','contact','panel','localize','arrival']:
        assert (a/f'复算{f}.log').read_text().strip().splitlines()[-1].startswith('MATCH '+f)
    assert (a/'浏览器.log').read_text().splitlines()==[f'{w} MATCH 120 18 6 112' for w in (1440,390,1024,768,320)]
    assert fleet.summary()==load(a/'调度.json')
    assert sha(run.FULL)==run.FROZEN and len(run.bank()['maps'])==40
    for folder in (run.MAIN,run.ALT,approach.EXTRA):
        for g in (run.GROUPS if folder!=approach.EXTRA else [approach.G]):
            path=folder/g
            meta=load(folder/'核验'/(g+'.json'))
            assert sha(path/'设计.json')==meta['design'] and sha(path/'回执.json')==meta['receipt']
            for k,v in meta['files'].items():assert sha(folder/'核验'/k)==v
            spec=approach.design() if folder==approach.EXTRA else run.plan(g,folder==run.ALT)
            assert load(path/'设计.json')==spec
            receipts=load(path/'回执.json')
            table=read(folder/'核验'/(g+'.csv'))
            votes=read(folder/'核验'/(g+'签收.csv'))
            assert spec['device'] is False and spec['standstill']['profile']=='combined'
            assert [v['episode'] for v in receipts]==spec['jobs']
            for job,entry,r in zip(spec['jobs'],receipts,table,strict=True):
                assert job[:3]==[r['batch'],r['site'],r['kind']]
                p=folder/r['source']
                assert sha(p)==r['trace']==entry['rec']['record']['record']['trace']
                assert sha(p.with_name('review.json'))==r['log']
                base=next(q for q in p.parents if q.name=='lookout')
                assert sha(base/'mask/alert'/(r['site']+'-rgb.npz'))==r['rgb']
                for kind in ['stand','raw','correction']:
                    assert sha(base/(r['site']+'-'+kind+'.npz'))==r[kind]
                for v in votes:
                    if v['site']==r['site']:
                        assert v['trace']==r['trace'] and sha(p.with_name('station'+v['station']+'.png'))==v['image']
    for name,mode,reason,left in [('完成','ok',None,[]),('跳闸','trip','trip',['空场/J501']),
                                   ('净空','unavailable','corridor',['单穿/J533']),('无接点','unavailable','missing',['单穿/J501'])]:
        doc=load(a/(name+'.json'))
        assert doc['state']==('REVIEW' if reason else 'COMPLETED')
        assert doc['remaining']==left and doc['simulated_contact']==mode and not doc['device'] and not doc['authorized']
        assert len(doc['runs'])==(1 if reason else 2)
        for e in doc['runs']:
            job=e['job']
            expected=agent.inspect(job)
            assert e['route']==expected['route']
            if name=='净空':
                assert not e['reproduced'] and not e['passed'] and expected['reason']==e['reason']==reason
                continue
            data=e['evidence']
            assert e['reproduced'] and data['reproduced'] and data['record']==expected
            g,site=job.split('/')
            root=run.ALT if e['route']=='EAST' else run.MAIN
            shots=agent.evidence(root,*agent.one(root,g,site))
            proof=agent.check(site,shots,expected['patrol_ok'],mode,2)
            assert proof==data['review'] and proof['reason']==(reason or 'matched')
            assert e['passed']==(reason is None)
    with tempfile.TemporaryDirectory() as tmp:
        atlas.generate(Path(tmp),5)
        for key in ['对照.csv','进站.csv','布局.csv','轨迹.json']:assert sha(a/'判读'/key)==sha(Path(tmp)/key)
        assert atlas.render(load(Path(tmp)/'轨迹.json'))==(a/'巡检预判.html').read_text()
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm),count(distinct family) FROM foresight_worlds')==(468,468,468,468,115)
        assert one('count(*),sum(baseline),sum(passed),sum(passed=3),sum(withheld) FROM foresight_fleet')==(40,94,112,36,6)
        assert one("count(*),count(path),sum(selected),sum(identical_images),sum(base_unknown) FROM foresight_selected")==(120,114,112,63428,2016)
        assert one("count(*),sum(qualified),sum(unknown),sum(exact_frames),sum(panels),sum(device) FROM foresight_patrol")==(140,114,2016,1118272,394,0)
        assert one("count(*) FROM foresight_stations")==(396,)
        assert one("count(*),sum(extra_ok) FROM foresight_approach")==(2,2)
        assert one('sum(strict500) FROM foresight_front')==(40,)
        assert one('sum(after_bins),min(quiet_ms),max(quiet_ms) FROM foresight_rear')==(0,720,1180)
        assert one('count(*),sum(review) FROM foresight_faults')==(126,3906)
        assert one('count(*) FROM foresight_arrival')==(24,)
        assert one('count(*) FROM foresight_axes')==(304,)
        assert one("round(rmse,4) FROM foresight_wheel WHERE arm='forward' AND sequence='D12' AND axis='RR_foot_joint'")== (2.6213,)
        assert one('count(*) FROM foresight_location')==(33,)
    return dict(frozen=120,qualified=112,additional=20,queue_runs=4,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'复验仿真.log').read_text().strip().endswith('MATCH check')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==57 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==148499+rec['new_paths'] and rec['restored_trees']==44 and rec['rebuilt_pages']==27
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(57,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['foresight_page']==sha(a/'巡检预判.html')
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3543,old=3543,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['foresight_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
