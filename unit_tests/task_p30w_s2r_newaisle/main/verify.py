"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_newaisle'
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
    assert len(cases)==295 and sum(list(cases.values())[:290])==3898
    for group in ["texture","grip","atlas","closed"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_newaisle/'+group]>0
    return cases



def local():
    from s2r_newaisle import design,atlas,distances,closure,boundary
    from s2r_newaisle.pin import DIGEST
    from tempfile import TemporaryDirectory
    from s2r_impulse.segment import output
    assert __debug__ and design.HERE==a and sha(design.BANK)==DIGEST
    bank=load(design.BANK)
    assert bank['versions']==design.versions() and bank['device'] is False
    assert sha(design.OLD.parent/'SHA256SUMS')==design.PREV
    assert sha(design.OLD/'巡检.sqlite3')==design.DBPIN
    assert 'PASS 32 maps, 96 trajectories, 288 station captures, 1 review, 0 unfinished' in (a/'地图检测.log').read_text()
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    orders=read(a/'巡检/工单.csv')
    runs=read(a/'巡检/执行.csv')
    v=read(a/'巡检/到站.csv')
    assert [r['site'] for r in orders if r['approved']=='0']==['V721']
    def encode(rows):return [{k:str(x) if x is not None else '' for k,x in q.items()} for q in rows]
    for s in design.IDS:
        bank_item=bank['maps'][s]
        assert design.allowed(bank_item,bank['closures'][s])
        doc=load(a/'三组重评'/(s+'.json'))
        assert doc['source']==sha(u/'assess.py') and doc['criteria']==sha(u/'closure.py')
        order,rows,stops=doc['evidence']
        assert order==closure.merge(rows)
        for group,expected in [([order],orders),(rows,runs),(stops,v)]:
            assert encode(group)==[item for item in expected if item['site']==s]
        for row in rows:
            f=a/'试验'/row['arm']/'ok'/s
            assert sha(f/'单穿/设计.json')==row['design']
            assert sha(f/'核验/单穿.csv')==row['score']
            assert sha(next(f.rglob(s+'-rgb.npz')))==row['rgb']
            assert (a/'日志'/(s+'_'+row['arm']+'.log.rc')).read_text().strip()=='0'
    with TemporaryDirectory() as folder:
        p=Path(folder)
        output(p,'配对',list(distances.compare(a)))
        rr=[boundary.read_case(a/'试验',s,arm,0) for s in design.IDS for arm in design.ARMS]
        rr.extend(boundary.read_case(a/'边界','V721',arm,-400) for arm in design.ARMS)
        output(p,'入区',rr)
        for file in p.iterdir():assert sha(file)==sha(a/'巡检'/file.name)
    for line in (a.parent/'closed/原件.sha256').read_text().splitlines():
        digest,path=line.split('  ',1)
        assert digest==sha(a.parents[2]/path)
    success,live,missing,blocked=[load(a/'调度'/(k+'.json')) for k in ('连续','实算','缺单','边界复核')]
    assert success['state']==live['state']=='COMPLETED' and live['method']=='dispatch'
    assert success['results'][:1]==live['results'] and len(success['results'])==2
    assert blocked['state']==missing['state']=='REVIEW' and blocked['pending']==missing['pending']==['V703']
    assert blocked['results'][0]['rejected']=='0|5.5' and not missing['results'] and missing['error']['kind']=='FileNotFoundError'
    for task in (success,live,missing,blocked):
        assert task['simulation'] and not any(task[f] for f in ('device','authorized','service'))
    from s2r_newaisle.shift import execute
    z=a/'班次'
    first,reopen,second,stop,fresh,restart=(load(z/(k+'.json')) for k in
        ('首段','重开检查','续跑','复核锁定','单图','单图重开'))
    assert first==dict(reopen,launched_now=2) and reopen['completed']==list(design.IDS[:2])
    assert reopen['state']=='PAUSED' and reopen['launched_now']==0
    assert first['plan']==stop['plan'] and second==dict(stop,launched_now=19)
    assert stop==execute(z/'全图','status') and stop['state']=='REVIEW'
    assert stop['method']=='replay-queue' and stop['completed']==list(design.IDS[:20])
    assert stop['blocked']=='V721' and stop['pending']==list(design.IDS[21:]) and stop['launched_now']==0
    assert fresh==dict(restart,launched_now=1) and restart==execute(z/'单图重算','status')
    assert restart['state']=='COMPLETED' and restart['method']=='dispatch' and restart['completed']==['V701']
    assert load(z/'单图重算/001-end.json')['report']==live and restart['launched_now']==0
    assert (z/'单图.log').read_text().count('DONE')==3
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert one('count(*),count(distinct family),count(distinct grid_cm),count(distinct shape_sha256) from aisle_worlds')==(532,123,532,532)
        assert one('count(*),sum(approved),sum(truth_reached) from aisle_visits')==(288,288,288)
        assert one('count(*),sum(qualified),sum(accepted),sum(approvals),sum(physics_steps),sum(exact_frames),sum(unknown) from aisle_patrol')==(96,96,94,288,85713600,851184,0)
        assert one('count(*),sum(approved) from aisle_orders')==(32,31)
        assert one('count(*),sum(duration_ms>0),sum(raw_ms>0) from aisle_boundary where offset_ms=0')==(96,94,93)
        assert one('count(*),sum(complete),sum(docked) from aisle_boundary where offset_ms=-400')==(3,3,3)
        assert one("count(*),sum(stations),max(body_overlap_ms) from aisle_counterfactual where source='fresh'")==(4,12,0)
        assert one("sum(lost) from aisle_masks where split='transfer' and width=12")==(111,)
        assert one('count(*) from aisle_wheels')==(768,)
        assert one('count(*) from aisle_pairs where paired_legs=4')==(64,)
    return dict(layouts=532,new=32,passed_all=31,visits=288,offline_trials=96,device=False,primary_images=851184)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==63 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==162276+rec['new_paths'] and rec['restored_trees']==50 and rec['rebuilt_pages']==33
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(63,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['aisle_page']==sha(a/'巡检地图.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==532 and obj['latest']['all_pass']==31
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3898,old=3898,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['newaisle_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
