"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_coast'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def suites():
    lines=(a/'regression-all.log').read_text().splitlines()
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
    assert len(cases)==172 and sum(list(cases.values())[:165])==2546
    for group in ['fresh','load','lead','view','fleet','atlas']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_coast/'+group]>0
    return cases


def local():
    assert (a/'recomputed.log').read_text().endswith('MATCH check\n')
    dispatch=[json.loads(x) for x in (a/'dispatch.log').read_text().splitlines()]
    routes=read(a/'汇总/调度.csv')
    assert len(dispatch)==67 and len(routes)==64
    assert all(not r['device'] and not r['started'] and r['result']=='REVIEW' for r in dispatch)
    assert [r['reason'] for r in dispatch[-3:]]==['HOME_HEADING','HOME_POSITION','UNKNOWN']
    assert all((d['site'],d['reason'],d['cases'],d['passed'])==(r['site'],r['decision'],int(r['tests']),int(r['passed']))
               for d,r in zip(dispatch[:64],routes,strict=True))
    for folder,checks,count in [('回放/standard','核验/standard',5),('回放/buffer','核验/buffer',43),
            ('新图/straight','核验/straight',32),('新图/pulse','核验/pulse',32),('提前/standard','早核/standard',5),
            ('提前/buffer','早核/buffer',21),('提前/new','早核/new',32)]:
        rows={(r['site'],r['kind']):r for r in read(a/checks/'任务.csv')}
        assert len(rows)==count
        root=a/folder
        plan=load(root/'设计.json')
        assert len(plan['jobs'])==count and not plan['rejected']
        for (s,k,g),receipt in zip(plan['jobs'],load(root/'回执.json'),strict=True):
            assert (s,k,g)==(receipt['site'],receipt['kind'],receipt['arm'])
            p=root/k/g
            assert receipt==load(p/(s+'-run.json'))
            row=rows[s,k]
            assert row['trace']==sha(root.parent/row['source'])==receipt['record']['trace']
            assert row['pose']==sha(p/(s+'-body.npz')) and row['gate_sha']==sha(p/(s+'-gate.json'))
            if row['reason']!='complete':assert int(row['post_review_nonzero'])==0
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('select count(*),count(distinct family),count(distinct grid_cm) from coast_worlds').fetchone()==(320,107,320)
        assert cx.execute('select count(*),sum(device),sum(approved) from coast_dispatch').fetchone()==(64,0,0)
        assert cx.execute('select count(*),sum(strict),sum(chosen),sum(signed),sum(rerun) from coast_full').fetchone()==(256,255,191,768,48)
        assert cx.execute('select count(*),sum(strict),sum(chosen),sum(signed) from sweep_runs').fetchone()==(256,246,184,766)
        assert cx.execute("select count(*),sum(chosen),sum(appearance_ms=entry_ms),min(deny_ms-entry_ms),max(deny_ms-entry_ms) from sweep_runs where phase='unmarked'").fetchone()==(64,0,64,20.,99.)
        assert cx.execute("select strategy,count(*),sum(chosen),sum(triggers) from coast_runs where plan='new' group by 1 order by 1").fetchall()==[('predict',32,30,28),('pulse',32,30,5),('straight',32,27,0)]
        assert cx.execute("select count(*),count(distinct trace),sum(signed) from coast_runs where plan='new'").fetchone()==(96,58,288)
        assert cx.execute("select count(*),sum(next_ms>0),max(next_ms) from coast_transition").fetchone()==(90,35,200)
        assert cx.execute("select count(*),sum(passed) from coast_windows").fetchone()==(128,24)
        assert cx.execute('select count(*) from coast_contact').fetchone()==(59,)
        assert cx.execute('select count(*) from coast_pairs_review').fetchone()==(138,)
        assert cx.execute('select count(*) from coast_nominal_hypotheses').fetchone()==(5,)
        assert cx.execute('select count(*) from coast_runs').fetchone()==(170,)
    view=load(a/'复盘回读.json')
    assert view['html']==sha(a.parent/'view/余转对照.html') and view['version']==load(a/'回读.json')['version']
    assert len(load(a/'来源.json')['files'])==8
    for s,ok,returned in [('T704_pulse',True,True),('T704_straight',False,False),('T702_predict',False,False),
                   ('S620_pulse_plusfast',True,True),('S601_pulse_left',False,True),('S606_pulse_left',False,True)]:
        item=json.loads((a/('one-'+s+'.log')).read_text().splitlines()[-1])
        assert item['simulation_only'] and not item['device'] and item['passed']==ok and item['returned']==returned
        assert item['trace']==sha(Path(item['evidence']))
    root=a.parent/'fleet'
    f=load(root/'回读.json')
    assert f['verified_files']==1926 and f['sha256']==sha(root/'平面备份.sqlite3') and not f['remote_uploaded']
    flat=load(root/'核验/汇总.json')
    assert flat['jobs']==flat['verified']==640 and flat['by_case']=={'nominal':320,'link':320}
    assert flat['same_route']==0 and flat['pairs']==64 and not flat['device']
    with db(root/'平面备份.sqlite3') as cx:
        assert cx.execute('PRAGMA integrity_check').fetchone()==('ok',)
        assert cx.execute('select count(*),count(distinct site),sum(done),sum(checks) from missions').fetchone()==(640,320,320,960)
    for name,state in [('agent-ok','COMPLETED'),('agent-lost','REVIEW')]:
        msg=load(a/(name+'.log'))
        assert msg['site']=='T704' and msg['status']==state and not msg['device'] and not msg['approved']
        ref,=[r for r in read(root/'核验/明细.csv') if r['site']==msg['site'] and r['case']==msg['case']]
        assert ref['raw_sha256']==msg['raw_sha256']
    for name in ['atlas','view']:
        rows=[json.loads(x.split(' ',1)[1]) for x in (a.parent/name/'webkit.log').read_text().splitlines()]
        assert len(rows)==2 and {r['width'] for r in rows}=={390,1320}
        assert all(r['ok'] and r['overflow']==0 for r in rows)
    return True
def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==41 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==85861+rec['new_paths'] and rec['restored_trees']==28 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(41,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2546,old=2546,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['coast_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
