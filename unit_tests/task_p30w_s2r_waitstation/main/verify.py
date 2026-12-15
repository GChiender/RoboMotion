"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_waitstation'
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
    assert len(cases)==280 and sum(list(cases.values())[:276])==3720
    for group in ["edge","load","sign"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_waitstation/'+group]>0
    return cases


def local():
    import tempfile
    from s2r_waitstation import scene,agent,board,audit
    assert __debug__ and a==scene.HERE and scene.integrity()
    for log in ('冻结','照明'):
        for line in (a/(log+'.sha256')).read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h,f
    for g,f,want in [('load','check.log','MATCH load 28 trials / 12 historical predictions / 536 wheel windows'),
                    ('sign','check.log','MATCH sign 12 predictions / 12 silent / 192 axis events'),
                    ('edge','终验.log','MATCH independent full paired render and guard')]:
        assert (a.parent/g/f).read_text().strip().endswith(want)
    assert (a/'浏览器.log').read_text().splitlines()==[f'MATCH {w} 96 2 2 0 10' for w in (1440,390,820,320)]
    assert board.render(a)==(a/'到站等候.html').read_text()
    assert sha(a/'评估/巡检.csv')==agent.REGISTER
    for name,case,s,other in [('完成','ok','K603','K615'),('故障','cut','K615','K603'),
                             ('误签','retag','K603','K615'),('视觉','ok','K610','K603')]:
        q=agent.dispatch('replay-queue',case,[s,other])
        good=name=='完成'
        assert 'error' not in q and q['state']==('COMPLETED' if good else 'REVIEW')
        assert q['simulation'] and not q['authorized'] and not q['device']
        assert q['pending']==([] if good else [other])
        assert dict(q,source='replay-queue' if name=='误签' else 'dispatch')==load(a/('队列'+name+'.json'))
        if name=='误签':assert q['results'][0]['approved']==3 and q['results'][0]['completed']==1
    for f in ('单穿.csv','单穿签收.csv','单穿.json'):
        assert sha(a/'试验/guard/K610/核验'/f)==sha(a/'光照复验/guard/K610/核验'/f)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'评估'
        audit.compare(a/'试验',out,10,'audit')
        assert {p.name:sha(p) for p in out.iterdir()}=={p.name:sha(p) for p in (a/'评估').iterdir()}
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm),count(distinct family) FROM station_worlds')==(500,500,500,500,115)
        assert one('count(*),sum(complete),sum(approvals),sum(alarm_signed),sum(steps),sum(exact_frames),sum(device) from ws_patrol')==(51,39,129,2,39145200,388290,0)
        assert one("count(*),sum(qualified),sum(complete),sum(old_pass),sum(unknown) from ws_patrol where arm='ok'")==(32,31,32,29,3)
        assert one("count(*),sum(approved),sum(ticks),sum(motion_ticks),min(delay_ms),max(delay_ms) from ws_stations where arm='ok'")==(96,96,6720,0,1400,1400)
        assert one("count(*),sum(quiet_ticks) from ws_patrol where complete=0 and quiet_ticks>=30")==(12,360)
        assert one("count(*),sum(approved) from ws_stations where arm='retag' and truth='alarm'")==(2,2)
        assert one("sum(unknown),sum(qualified),sum(retries) from ws_patrol where arm='guard'")==(7,0,2)
        assert one("count(*),sum(strict),sum(shared) from ws_calibration")==(192,8,141)
        assert one("sum(strict) from ws_calibration where kind='wheel'")==(0,)
        assert one("sum(old_miss),sum(new_miss) from ws_masks")==(120,60)
    return dict(layouts=500,compared=32,qualified=31,checks=141,queue_runs=4,device=False)
def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'重评.log').read_text().strip().endswith('MATCH check 51 141 94')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==60 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==157780+rec['new_paths'] and rec['restored_trees']==47 and rec['rebuilt_pages']==30
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(60,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['waitstation_page']==sha(a/'到站等候.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3720,old=3720,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['waitstation_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
