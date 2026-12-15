"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_unseen'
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
    assert len(cases)==261 and sum(list(cases.values())[:256])==3500
    for group in ["phase","clock","optic","cadence"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_unseen/'+group]>0
    return cases


def local():
    from s2r_unseen import run,agent,detour,rating,atlas,rooms,diagnostic
    from s2r_frontier.bundle import check
    import tempfile
    assert __debug__ and a==rooms.HERE
    for f in ['phase','optic','clock','cadence']:
        assert (a/f'复算{f}.log').read_text().strip().splitlines()[-1].startswith('MATCH '+f)
    assert (a/'浏览器.log').read_text().splitlines()==[f'{w} MATCH 96 + 3' for w in (1440,390,1024,768,320)]
    assert agent.fleet()==load(a/'调度.json')
    assert sha(run.BANK)==run.FROZEN and len(rooms.validate(load(run.BANK))['maps'])==32
    root=run.MAIN
    for folder in [root,a/'东廊']:
        for g in run.base.GROUPS:
            path=folder/g
            meta=load(folder/'核验'/(g+'.json'))
            assert sha(path/'设计.json')==meta['design'] and sha(path/'回执.json')==meta['receipt']
            for k,v in meta['files'].items():assert sha(folder/'核验'/k)==v
            if folder==root:
                spec,receipts=rating.ledger(g,path)
                table,votes=agent.rows(g)
            else:
                spec=detour.plan(g)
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
    for task,code,state,done,left in [('完成',0,'COMPLETED',['单穿/Z431','后向/Z432'],[]),('中止',3,'REVIEW',['空场/Z426'],['单穿/Z431'])]:
        report=load(a/(task+'.json'))
        assert int((a/(task+'.rc')).read_text())==code and report['state']==state
        assert report['remaining']==left and not report['device'] and not report['authorized']
        assert [v['job'] for v in report['runs']]==done
        for v in report['runs']:
            assert v['matched'] and v['evidence']==dict(agent.inspect(v['job']),reproduced=True)
            assert v['passed']==v['evidence']['patrol_ok']
    with tempfile.TemporaryDirectory() as tmp:
        obj=atlas.generate(Path(tmp))
        for key in ['路径.csv','补测.csv','布局.csv','足迹.json']:assert sha(root/'核验'/key)==sha(Path(tmp)/key)
        assert atlas.render(obj)==(a/'陌生地图.html').read_text()
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm) FROM unseen_worlds')==(428,)*4
        assert one("count(*),sum(passed=3),sum(bad) FROM unseen_fleet")==(32,31,243)
        assert one("count(*),sum(qualified),sum(unknown),sum(exact_frames),sum(restarts),sum(panels),sum(observed),sum(pending),sum(terminal_only) FROM unseen_patrol WHERE variant='试验'")==(96,93,243,825884,64,285,412751,130,61)
        assert one("count(*),sum(qualified),sum(panels),sum(unknown) FROM unseen_patrol WHERE variant='东廊'")==(3,3,9,0)
        assert one("count(*),sum(invalid_to_clear),sum(six) FROM unseen_incident WHERE box=6")==(3,243,243)
        assert one("sum(invalid_to_clear) FROM unseen_incident WHERE box<>6")==(0,)
        assert one('sum(rear_check),min(quiet_ms),max(quiet_ms),sum(after_bins) FROM unseen_rear')==(32,720,980,0)
        assert one('sum(strict500) FROM unseen_front')==(32,)
        assert one('count(*) FROM unseen_rate_axes')==(152,)
        assert one("round(rmse,4) FROM unseen_rate_axes WHERE arm='full' AND sequence='D12' AND axis='RR_foot_joint'")== (1.8371,)
        assert one("round(yaw_rmse_deg,4) FROM unseen_rate WHERE arm='full' AND sequence='C184'")== (1.2213,)
        assert one('count(*) FROM unseen_frames')==(1531,)
        assert one('count(*) FROM unseen_inputs')==(12,)
    return dict(frozen=96,qualified=93,additional=3,queue_runs=3,device=False)

def report():
    local();tests=suites()
    assert (a/'复验仿真.log').read_text().strip().endswith('MATCH check')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==56 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==145452+rec['new_paths'] and rec['restored_trees']==43 and rec['rebuilt_pages']==26
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(56,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['unseen_page']==sha(a/'陌生地图.html')
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3500,old=3500,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['unseen_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
