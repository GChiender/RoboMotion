"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_camloop'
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
    assert len(cases)==303 and sum(list(cases.values())[:299])==4038
    for group in ["encoder","boot","fault"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_camloop/'+group]>0
    return cases


def local():
    from s2r_camloop import atlas, audit, timing
    from s2r_newaisle.pin import DIGEST
    import numpy as np
    assert __debug__ and timing.HERE==a and sha(a/'新布局.json')==DIGEST
    assert sha(audit.prev.HERE.parent/'SHA256SUMS')==timing.BASE
    assert 'PASS 96 · 1366 / 390 / 320' in (a/'浏览器.log').read_text()
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    for n in ['boot','fault','encoder']:
        assert 'MATCH '+n in (a/(n+'-verify.log')).read_text()
    for name in ('本机时延','二十毫秒','通过示例','单图复跑','保留复核'):
        r=load(a/'调度'/(name+'.json'))
        assert not (r['authorized'] or r['device'] or r['live_provider']) and r['simulation']
        assert r['state']==('COMPLETED' if name in ('通过示例','单图复跑') else 'REVIEW') and 'error' not in r
        assert r['pending']==([] if r['state']=='COMPLETED' else ['V703'])
    rows=read(a/'巡检/执行.csv')
    assert len(rows)==96
    for row in rows:
        p=a/'试验'/row['profile']/'4/ok'/row['site']
        assert sha(p/row['source'])==row['trace'] and sha(p/'单穿/camera.npz')==row['clock_sha']
        assert sha(next(p.rglob('async.npz')))==row['bus_sha'] and sha(next(p.rglob('hold.npz')))==row['peaks']
        assert sha(next(p.rglob(row['site']+'-rgb.npz')))==row['rgb_sha']
        assert sha(p/'单穿/设计.json')==row['design']
    assert {r['site'] for r in read(a/'巡检/工单.csv') if r['fast_result']=='REVIEW'}=={'V701','V707','V719','V721'}
    for p in ['复跑','单图再验']:
        for f in (a/p/'试验').rglob('*'):
            if f.is_file():assert sha(f)==sha(a/'试验'/f.relative_to(a/p/'试验')),f
    budgets=audit.sweep()
    assert [{k:str(v) if v is not None else '' for k,v in r.items()} for r in budgets]==read(a/'巡检/相位.csv')
    assert [r['expired'] for r in budgets if r['profile']=='edge10']==[0]*20
    seq=audit.sequence('native')
    assert (seq[1:,3]-seq[:-1,1]+seq[:-1,5]).max()==219759852
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('select '+q).fetchone()
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256) from aisle_worlds')==(532,532,532)
        assert one('count(*),count(distinct site),sum(pairs),sum(delivered),sum(pixels),sum(complete) from camloop_patrol')==(96,32,144918,144819,289836,32)
        assert one('count(*),sum(within) from camloop_visits')==(96,96)
        assert one('count(*),sum(approved),min(body_before_ms) from camloop_patrol where profile="edge10"')==(32,32,946.5)
        assert one('count(*),min(fault_ms),max(fault_ms),sum(complete) from camloop_patrol where profile="native"')==(32,140,140,0)
        assert one('count(*),min(fault_ms),max(fault_ms),max(yaw_ramp_ms),max(remaining_motion_ms) from camloop_patrol where profile="edge20"')==(32,9060,9060,320,1020)
        assert one('count(*) from camloop_review')==(68,)
        assert one('count(*) from camloop_fault')==(42,)
    return dict(layouts=532,simulations=138,passes_at_recorded_latency=0,hypothetical_completions=32,offline_queue=28,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==65 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==170641+rec['new_paths'] and rec['restored_trees']==52 and rec['rebuilt_pages']==35
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(65,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['cam_page']==sha(a/'巡检地图.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==532 and obj['latest']['offline_candidates']==28
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-4038,old=4038,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['camloop_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
