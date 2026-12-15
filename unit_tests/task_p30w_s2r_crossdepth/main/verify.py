"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_crossdepth'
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
    assert len(cases)==299 and sum(list(cases.values())[:295])==3982
    for group in ["phase","twins","common"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_crossdepth/'+group]>0
    return cases



def local():
    from s2r_crossdepth import scene,orders,clockfit,atlas,score,process
    from s2r_newaisle.pin import DIGEST
    from s2r_newaisle import closure
    assert __debug__ and scene.HERE==a
    assert sha(scene.PREVIOUS.parent/'SHA256SUMS')==scene.BASE and sha(a/'新布局.json')==DIGEST
    assert 'PASS 32 maps, 96 trajectories, 288 station captures, 4 review, 0 unfinished' in (a/'浏览器.log').read_text()
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    assert len(clockfit.table())==401
    docs=[load(a/'重评'/(site+'.json')) for site in scene.IDS]
    assert len(docs)==32
    def compare(rows,name):
        actual=[{k:str(x) if x is not None else '' for k,x in r.items()} for r in rows]
        assert actual==read(a/'巡检'/(name+'.csv')),name
    compare([orders.gate(d) for d in docs],'工单')
    for k,title in [('clocks','相机'),('events','时窗'),('checks','横穿'),('group','执行'),('visits','到站')]:
        compare([q for d in docs for q in d[k]],title)
    for site,d in zip(scene.IDS,docs,strict=True):
        assert d['site']==site and d['signature']==process.signatures()
        old=load(scene.PREVIOUS/'三组重评'/(site+'.json'))['evidence'][1]
        for prev,row in zip(old,d['group'],strict=True):
            assert prev['site']==site==row['site']
            assert all(prev[k]==row[k] for k in ('plant','command','mit','route_sha','shape_sha256','tasks'))
            assert prev['rgb']!=row['rgb'] and prev['trace']!=row['trace']
            loc=a/'试验'/row['arm']/'ok'/site
            assert sha(loc/'核验/单穿.csv')==row['score'] and sha(loc/'单穿/设计.json')==row['design']
            assert (a/'日志'/(site+'_'+row['arm']+'.log.rc')).read_text().strip()=='0'
        assert [z for x,y in zip(old,d['group']) for z in score.pair(x,y)]==d['checks']
    for p in (a/'调度').glob('*.json'):
        info=load(p)
        assert info==orders.queue(info['planned'],validate=False)
        assert not (info['device'] or info['authorized'] or info['service'] or info['field_authorized'])
    assert load(a/'调度/连续.json')['state']=='COMPLETED'
    for key in ('浅入区','原单复核'):
        r=load(a/'调度'/(key+'.json'))
        assert r['state']=='REVIEW' and r['pending']==['V703'] and r['results'][0]['qualified']==0
    for line in (a.parent/'common/原件.sha256').read_text().splitlines():
        h,path=line.split('  ',1)
        assert sha(a.parents[2]/path)==h
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256) from aisle_worlds')==(532,532,532)
        assert one('count(*),sum(approved),sum(truth_reached) from depth_visits')==(288,288,288)
        assert one('count(*),sum(approved),sum(combined),sum(physics_steps),sum(exact_frames),sum(cross_mid),min(body_before_ms) from depth_history')==(96,96,84,85713600,851184,48,1035.5)
        assert one('count(*),sum(confirmed) FROM (SELECT site,combined as confirmed FROM depth_orders)')==(32,28)
        assert one('count(*),sum(qualified_depth) from depth_zone where distance=1.4')==(96,84)
        assert one('count(*) from depth_axes')==(736,)
        assert one('count(*),sum(stale_release) from depth_failures')==(20,1)
        assert one('count(*) from depth_real_clocks')==(401,)
        assert one('count(*),sum(shift_ms>0),sum(shift_ms<0) from depth_cameras')==(480,368,16)
        assert one('count(*) from depth_pairs')==(64,)
    return dict(simulation_only=True,layouts=532,primary=96,completed=96,visits=288,passed_new=32,passed_both=28,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==64 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==166243+rec['new_paths'] and rec['restored_trees']==51 and rec['rebuilt_pages']==34
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(64,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['depth_page']==sha(a/'巡检地图.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==532 and obj['latest']['all_pass']==28
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3982,old=3982,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['crossdepth_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
