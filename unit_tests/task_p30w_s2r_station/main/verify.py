"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_station'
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
    assert len(cases)==272 and sum(list(cases.values())[:267])==3600
    for group in ["drive","timing","loc","lateral"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_station/'+group]>0
    return cases


def local():
    import tempfile
    from s2r_station import run,agent,atlas,rooms,collect,tour_verify
    assert __debug__ and a==rooms.HERE
    for g in ('drive','loc','timing','lateral'):
        assert (a/f'复算{g}.log').read_text().strip().splitlines()[-1].startswith('MATCH '+g)
    assert (a/'浏览器.log').read_text().splitlines()==[f'MATCH {w} 32 maps / 32 cases' for w in (1440,390,820,320)]
    from s2r_station import registry
    assert registry.render(registry.rows())==(a/'环境目录.html').read_text()
    assert (a/'目录浏览器.log').read_text().splitlines()==[f'MATCH registry {w} 500 468 32 4 1 0' for w in (1440,390,320)]
    assert agent.fleet()==load(a/'调度.json')
    assert sha(run.BANK)==run.FROZEN and len(rooms.validate(run.bank())['maps'])==32
    for log in ('冻结','接点'):
        for line in (a/(log+'.sha256')).read_text().splitlines():
            h,path=line.split('  ',1)
            assert sha(Path(path))==h
    agent.audit()
    assert tour_verify.replay(a/'全图签收')==dict(missions=32,stations=96,samples=192)
    for name,event,mode,state,count in [
        ('完成','ok','hybrid','COMPLETED',2),('无接点','absent','hybrid','REVIEW',1),
        ('跳闸','trip','gpt','REVIEW',1),('双假','common','hybrid','REVIEW',1)]:
        d=load(a/(name+'.json'))
        assert not d['authorized'] and not d['device'] and d['simulation']
        assert d['event']==event and d['provider']==mode and d['state']==state and len(d['results'])==count
        assert set(d['planned'])==set(agent.SITES)
        root=agent.ROOT/event/mode
        info=agent.matrix(root,agent.c.spec(mode,event))
        for site,result in zip(d['planned'][:count],d['results'],strict=True):
            row,steps=agent.check_stop(root,site,info[site],event,mode)
            assert result==dict(**row,checks=steps,device=False,reproduced=True)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        collect.navigation(out,8)
        collect.contacts(out,8)
        assert {p.name:sha(p) for p in out.iterdir()}=={p.name:sha(p) for p in (a/'复核').iterdir()}
        assert atlas.render(atlas.data(out))==(a/'逐站复核.html').read_text()
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm),count(distinct family) FROM station_worlds')==(500,500,500,500,115)
        assert one('count(*),sum(before),sum(after),sum(identical_frames) FROM station_pairs')==(32,32,32,157884)
        assert one('count(*),sum(accepted),sum(rechecked) FROM station_checks')==(64,64,2394)
        assert one('count(*),sum(qualified),sum(alarm_signed),sum(device),sum(exact_frames) FROM station_patrol')==(96,68,4,0,723232)
        assert one('count(*),count(contact_reason) FROM station_stations')==(260,68)
        assert one('count(*),sum(qualified) FROM station_tours')==(32,32)
        assert one('count(*),sum(stopped),sum(completed),sum(passed),sum(alarm_signed),min(disabled_ticks) FROM station_receipts')==(32,24,8,4,4,30)
        assert one('count(*),sum(same_plan*same_state*same_images*same_panel*same_status) FROM station_providers')==(16,16)
        assert one('count(*) FROM station_timing_responses')==(656,)
        assert one('count(*),count(distinct clip) FROM station_lateral')==(8,4)
    return dict(frozen_pairs=32,qualified_routes=64,contact_trials=32,tours=32,queue_runs=5,device=False)
def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'重评.log').read_text().strip().endswith('MATCH check')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==58 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==152774+rec['new_paths'] and rec['restored_trees']==45 and rec['rebuilt_pages']==28
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(58,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['station_page']==sha(a/'逐站复核.html')
    obj=load(u/'项目目标.json')
    assert obj['agent']['directory_sha256']==sha(a/'环境目录.html')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'rerun.sh')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3600,old=3600,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['station_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
