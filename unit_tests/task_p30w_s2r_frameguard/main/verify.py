"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_frameguard'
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
    assert len(cases)==311 and sum(list(cases.values())[:307])==4153
    for group in ["motion","real","pipe"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_frameguard/'+group]>0
    return cases


def local():
    from s2r_frameguard import atlas,audit,run
    from s2r_pairpath.schedule import plan
    from s2r_newaisle.pin import DIGEST
    assert __debug__ and run.HERE==a and sha(a/'新布局.json')==DIGEST
    assert sha(run.PREV.parent/'SHA256SUMS')==run.PIN
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    assert 'PASS 140 trials' in (a/'atlas.log').read_text()
    for name in ('motion','real','pipe'):
        assert 'MATCH '+name in (a/(name+'-verify.log')).read_text()
    assert 'MATCH 204' in (a/'复算.log').read_text()
    for name,n in [('日志',140),('开场日志',24),('持续日志',40)]:
        files=list((a/name).glob('*.rc'))
        assert len(files)==n and all(f.read_text().strip()=='0' for f in files)
    rows=read(a/'巡检/执行.csv')
    index={(r['site'],r['profile']):r for r in rows}
    assert list(index)==run.JOBS
    for r in rows:
        base=a/'试验'/r['profile']/'4/ok'/r['site']
        assert sha(base/r['source'])==r['trace'] and sha(base/'单穿/guard.npz')==r['monitor']
    raw=a/'独立复跑/试验/front/4/ok/V702'
    inventory=lambda b:{p.relative_to(b):sha(p) for p in b.rglob('*') if p.is_file()}
    assert len(inventory(raw))>20 and inventory(raw)==inventory(a/'试验/front/4/ok/V702')
    sites=plan()[1]
    for name in ('front','rear','both','clean','复跑','excluded'):
        d=load(a/'调度'/(name+'.json'))
        assert d['simulation'] and d['rx20_hypothesis'] and not d['live_provider'] and not d['device']
        assert 'error' not in d and not d['authorized']
        expected={'复跑':['V702','V703'],'excluded':['V721','V722']}.get(name,sites)
        assert d['planned']==expected
        assert d['pending']==([] if name=='clean' else expected[1:])
        assert [e['site'] for e in d['results']]==(expected if name=='clean' else expected[:1])
        for item in d['results']:
            row=index[item['site'],d['profile']]
            assert row['trace']==item['trace'] and item['device'] is False and item['terminal']==row['reason']
        if name=='clean':
            assert d['state']=='COMPLETED' and sum(e['approved'] for e in d['results'])==84
        else:assert d['state']=='REVIEW'
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256) from aisle_worlds')==(532,532,532)
        assert one('count(*),count(distinct site),sum(pairs),sum(delivered),sum(pixels),sum(complete) from frameguard_patrol')==(140,32,217180,217044,434360,46)
        assert one('count(*),sum(within) from frameguard_visits')==(138,138)
        assert one('sum(qualified),sum(prior_both),sum(raw_alerts),sum(outside) from frameguard_patrol where profile="clean"')==(32,28,21,0)
        assert one('count(*),min(fault_ms),max(fault_ms),sum(complete) from camloop_patrol where profile="native"')==(32,140,140,0)
        assert one('count(*),min(latency_ms),max(latency_ms),max(zero_ms),max(quiet_ms) from frameguard_patrol where reason="camera_stuck"')==(94,100,500,320,1020)
        assert sorted(r['site'] for r in rows if r['profile']=='rear' and not r['fault_ms'])==['V707','V717']
        assert one('count(*) from frameguard_review')==(112,)
        assert one('count(*),sum(pairs) from frameguard_first')==(24,53818)
        assert one('count(*),sum(issued_ticks),sum(released) from frameguard_first where arm="ongoing"')==(6,0,0)
        assert one('count(*),sum(pairs) from frameguard_extended')==(40,32729)
        assert one('count(*),min(latency_ms),max(latency_ms) from frameguard_extended where reason="camera_stuck"')==(34,400,400)
        assert one('count(*),sum(extra) from frameguard_control')==(32,0)
        assert one('count(*),sum(delta<0) from frameguard_axes where axis like "%_joint"')==(16,14)
        assert one('count(*) from frameguard_axes where axis in ("gyro_x","gyro_y","gyro_z")')==(3,)
    return dict(layouts=532,main=140,opening=24,extended=40,hypothetical_completed=32,
        offline_queue=28,passes_at_recorded_latency=0,camera_lockouts=94,missed=2,device=False)
def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==67 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==179857+rec['new_paths'] and rec['restored_trees']==54 and rec['rebuilt_pages']==37
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(67,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['frameguard_page']==sha(a/'巡检地图.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==532 and obj['latest']['offline_candidates']==28
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-4153,old=4153,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['frameguard_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
