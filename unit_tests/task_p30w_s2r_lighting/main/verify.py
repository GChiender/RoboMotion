"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_lighting'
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
    assert len(cases)==252 and sum(list(cases.values())[:245])==3379
    for group in ['real','guard','motion','approach','settle','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_lighting/'+group]>0
    return cases


def local():
    from s2r_lighting import agent,run,view,routes
    from s2r_jointpatrol import coverage
    source=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
    assert coverage.csv_text(source)==(coverage.HERE/'环境索引.csv').read_bytes()
    for part in ('real','guard','motion','approach','settle','view'):
        assert (a/('复算'+part+'.log')).read_text().strip().splitlines()[-1].startswith('MATCH '+part)
    assert (a/'浏览器.log').read_text().splitlines()==[f'{w} MATCH 96' for w in (1440,390,1024,768,320)]
    assert (a/'环境浏览器.log').read_text().splitlines()==[f'{w} MATCH atlas 396' for w in (1440,390,1024,768,320)]
    assert (a/'环境复算.log').read_text().strip()=='MATCH atlas 396 107 '+sha(a/'巡检环境.html')
    assert agent.fleet()==load(a/'调度.json')
    assert agent.inspect('改线空场','W112')==load(a/'对照.json')
    assert sha(a.parent/'view/正式/双摄光照.html')==hashlib.sha256(view.render(a).encode()).hexdigest()
    assert (a/'返航对照.html').read_text()==routes.render(load(a/'返航轨迹.json'))
    details={}
    for label,n in agent.STAGES.items():
        base,engine,g=agent.spec(label)
        rows=agent.read(label)
        assert (a/('复核'+label+'.log')).read_text().splitlines()[-1].startswith('MATCH '+g+' 32 96 ')
        spec=engine.plan(g)
        assert len(rows)==n and spec==load(base/g/'设计.json')
        assert [[r['batch'],r['site'],r['kind']] for r in rows]==[j[:3] for j in spec['jobs']]
        for r in rows:
            assert r['device']=='0'
            f=base/r['source']
            assert sha(f)==r['trace'] and sha(f.with_name('review.json'))==r['log']
            assert sha(f.parent.parent/'case.json')==r['case_sha'] and sha(f.parent.parent/'monitor.npz')==r['monitor']
            d=next(p for p in f.parents if p.name=='lookout')
            assert sha(d/'mask/alert'/(r['site']+'-rgb.npz'))==r['rgb']
            for k,suffix in [('raw','-raw.npz'),('correction','-correction.npz')]:
                if r[k]:assert sha(d/(r['site']+suffix))==r[k]
            details[label,r['site'],r['batch']]=agent.detail(r)
    assert len(details)==192 and sum(v['patrol_ok'] for v in details.values())==106
    for mode,n in [('原路',0),('改线',27)]:
        assert sum(e['ok'] for e in load(a/'调度.json')['jobs'] if e['mode']==mode)==n
    for name,h in load(a/'核验/配对.json')['files'].items():
        assert sha(a/'核验'/name)==h
    paths=sorted(a.glob('*复跑.log'));assert len(paths)==6
    for f in paths:
        item=json.loads(f.read_text().splitlines()[-1])
        group=item.pop('group')
        assert item.pop('reproduced') and not item['authorized'] and not item['device']
        photos=item.pop('receipts')
        assert item==details[group,item['site'],item['batch']]
        base,_,g=agent.spec(group)
        ref=read(base/'核验'/(g+'签收.csv'))
        assert list(map(agent.stringify,photos))==[p for p in ref if p['site']==item['site'] and p['batch']==item['batch']]
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('select '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256),count(distinct family) from jointpatrol_worlds')==(396,396,396,107)
        assert one('count(*),count(distinct site),count(distinct family),sum(device) from scenecam_patrol')==(96,32,8,0)
        assert one('count(*),sum(complete),sum(qualified),sum(unknown),sum(exact_frames) from scenecam_patrol')==(96,93,15,92,862200)
        assert one('sum(frames),sum(arrived),sum(observed),sum(pending),sum(terminal_only) from scenecam_patrol')==(431100,431001,430911,99,90)
        assert one('count(*),sum(accepted),sum(alarm_signed),sum(pending) from scenecam_stations')==(287,286,0,1)
        assert one('count(*),sum(comparison),sum(rear_check),min(quiet_ms),max(quiet_ms),min(cmd_zero_ms),max(cmd_zero_ms) from scenecam_back')==(32,32,29,720,1280,180,180)
        assert one('count(*),sum(strict500) from scenecam_front')==(32,32)
        assert one('count(*),sum(invalid),sum(linked) from scenecam_edges')==(96,92,85)
        assert one('count(*) from scenecam_matched')==(96,)
        assert one('count(*) from scenecam_all where device<>0')==(0,)
        assert one('count(*) from scenecam_d_axes')==(266,)
        assert one("count(*),count(distinct site),count(distinct family),sum(device) from lighting_patrol")==(192,32,8,0)
        assert one("count(*),sum(complete),sum(qualified),sum(unknown),sum(exact_frames),sum(extra),sum(wait_ms),sum(terminal) from lighting_patrol where variant='原路'")==(96,93,15,78,865788,77,302940,1)
        assert one("count(*),sum(complete),sum(qualified),sum(unknown),sum(exact_frames),sum(extra),sum(restarts),sum(terminal) from lighting_patrol where variant='改线'")==(96,94,91,0,848792,0,64,0)
        assert one("sum(frames),sum(arrived),sum(observed),sum(pending),sum(terminal_only) from lighting_patrol")==(857290,857088,856912,202,176)
        assert one("count(*),sum(accepted),sum(alarm_signed),sum(pending) from lighting_stations")==(576,574,0,2)
        assert one("count(*),sum(strict500) from lighting_patrol where cohort='单穿'")==(64,64)
        assert one("count(*),sum(three),sum(strict) from lighting_real_motion")==(10602,10600,10598)
        assert one("count(*),sum(new_qualified-lit_qualified),sum(new_qualified<lit_qualified) from lighting_three_way")==(96,76,0)
        assert one("count(*) from lighting_physics")==(160,)
        assert one("count(*) from lighting_all where device<>0")==(0,)
    for name,rc,state,keys,remaining in [
            ('放行',0,'COMPLETED',['改线空场/W101','改线空场/W102'],[]),
            ('阻断',3,'REVIEW',['原路空场/W101'],['原路空场/W102'])]:
        q=load(a/(name+'.json'))
        assert int((a/(name+'.rc')).read_text())==rc and q['state']==state
        assert not q['device'] and not q['authorized'] and q['remaining']==remaining
        assert [it['job'] for it in q['runs']]==keys
        for row in q['runs']:
            data=row['evidence']
            assert data['reproduced'] and row['matched'] and row['passed']==data['patrol_ok']
            assert data['trace']==row['trace']==details[data['group'],data['site'],data['batch']]['trace']
            assert not data['authorized'] and not data['device']
    return dict(jobs=len(details),reproduced=len(paths),queue_executions=3,device=False)


def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==54 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==136857+rec['new_paths'] and rec['restored_trees']==41 and rec['rebuilt_pages']==24
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(54,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['return_page']==sha(a/'返航对照.html')
    assert rec['lighting_page']==sha(a.parent/'view/正式/双摄光照.html')
    obj=load(u/'项目目标.json')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检环境.html')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3379,old=3379,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['lighting_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
