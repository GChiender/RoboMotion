"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_pairpath'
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
    assert len(cases)==307 and sum(list(cases.values())[:303])==4101
    for group in ["cadence","link","outage","content"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        if group!="content":assert cases['task_p30w_s2r_pairpath/'+group]>0
    return cases


def local():
    from s2r_pairpath import atlas, response, stages, bounds
    from s2r_newaisle.pin import DIGEST
    assert __debug__ and stages.HERE==a and sha(a/'新布局.json')==DIGEST
    assert sha(response.old.HERE.parent/'SHA256SUMS')==stages.BASE
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    assert 'PASS' in (a/'atlas.log').read_text()
    for n in ('cadence','outage','link','content'):
        assert 'MATCH '+('repeated' if n=='content' else n) in (a/(n+'-verify.log')).read_text()
    assert 'MATCH 70 32 180 494156' in (a/'复算.log').read_text()
    for name in ('本机时延','重跑','相位超时','通过示例','理想出队','旧复核'):
        r=load(a/'调度'/(name+'.json'))
        assert not (r['authorized'] or r['device'] or r['live_provider']) and r['simulation']
        assert r['state']==('COMPLETED' if name in ('通过示例','重跑') else 'REVIEW') and 'error' not in r
        assert r['pending']==([] if r['state']=='COMPLETED' else ['V704' if name=='理想出队' else 'V703'])
    from s2r_pairpath.schedule import plan
    catalog,sites=plan()
    assert [{k:str(v) if v is not None else '' for k,v in r.items()} for r in catalog]==read(a/'环境清单.csv')
    assert len({r['family'] for r in catalog})==123
    assert len({r['family'] for r in catalog if r['mode']})==8
    for tag in ['native','rx20','rx20p14']:
        order=load(a/f'排单-{tag}.json')
        assert order['planned']==sites and order['held_by_prior']==['V701','V707','V719','V721']
        assert not (order['authorized'] or order['device'] or order['live_provider'] or order['transit_between_sites'])
        assert order['simulation'] and 'error' not in order
        logged=response.old.HERE if tag=='native' else a
        traces={r['site']:r['trace'] for r in read(logged/'巡检/执行.csv') if r['profile']==tag}
        assert all(r['trace']==traces[r['site']] for r in order['results'])
        if tag=='rx20':
            assert order['state']=='COMPLETED' and order['pending']==[]
            assert [r['site'] for r in order['results']]==sites and sum(r['approved'] for r in order['results'])==84
        else:
            assert order['state']=='REVIEW' and order['pending']==sites[1:]
            result,=order['results']
            assert result['site']==sites[0] and result['fault_ms']==(140 if tag=='native' else 278100)
    rows=read(a/'巡检/执行.csv')
    assert len(rows)==70
    for row in rows:
        p=a/'试验'/row['profile']/'4/ok'/row['site']
        assert sha(p/row['source'])==row['trace'] and sha(p/'单穿/camera.npz')==row['clock_sha']
        if row['pending_station']:
            assert row['site']=='V706' and sha((p/row['source']).with_name('station3.png'))==row['pending_photo']
    for p in ['单图再验','单图重跑']:
        sub=a/p/'试验'
        files={f.relative_to(sub):sha(f) for f in sub.rglob('*') if f.is_file()}
        assert len(files)>20 and all(sha(a/'试验'/k)==v for k,v in files.items())
    assert [{k:str(v) if v is not None else '' for k,v in r.items()} for r in bounds.sweep()]==read(a/'分析/跨钟.csv')
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('select '+q).fetchone()
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256) from aisle_worlds')==(532,532,532)
        assert one('count(*),count(distinct site),sum(pairs),sum(delivered),sum(pixels),sum(complete) from pairpath_patrol')==(70,32,247078,247011,494156,32)
        assert one('count(*),sum(within) from pairpath_visits')==(180,180)
        assert one('sum(qualified),sum(prior_both),min(body_before_ms) from pairpath_patrol where profile="rx20"')==(32,28,980.5)
        assert one('count(*),min(fault_ms),max(fault_ms),sum(complete) from camloop_patrol where profile="native"')==(32,140,140,0)
        assert one('count(*),min(fault_ms),max(fault_ms),max(zero_ms),max(quiet_ms) from pairpath_patrol where profile="rx20p14"')==(32,278100,278100,320,960)
        assert one('count(*),min(fault_ms),max(fault_ms) from pairpath_patrol where profile="zeroDQ"')==(6,277180,277180)
        assert one('count(*) from pairpath_review')==(42,)
        assert one('count(*) from pairpath_fault')==(48,)
        assert one('count(*) from pairpath_repeated')==(444,)
        assert one('count(*) from pairpath_inference')==(2304,)
        assert one('count(*) from pairpath_capture where history_deficit_ns>0')==(142,)
        assert one('count(*) from pairpath_budgets where arm="rx20" and gaps>0')==(8,)
    return dict(layouts=532,main=70,extra=48,passes_at_recorded_latency=0,hypothetical_completions=32,offline_queue=28,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==66 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==175446+rec['new_paths'] and rec['restored_trees']==53 and rec['rebuilt_pages']==36
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(66,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['pairpath_page']==sha(a/'巡检地图.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==532 and obj['latest']['offline_candidates']==28
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-4101,old=4101,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['pairpath_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
