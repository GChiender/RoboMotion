"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_impulse'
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
    assert len(cases)==290 and sum(list(cases.values())[:285])==3825
    for group in ["echo","sight","hold","lens"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_impulse/'+group]>0
    return cases



def local():
    from s2r_impulse import context,grid,join,lens
    from collections import Counter
    from tempfile import TemporaryDirectory
    assert __debug__ and a==context.HERE
    assert sha(a.parents[1]/"task_p30w_s2r_driveclock/SHA256SUMS")==context.PREV
    for file,h in context.REGISTER.items():assert sha(a/'巡检'/file)==h
    from s2r_impulse import atlas,edge_check
    proof=load(a/'地图回读.json')
    assert proof['viewer']==sha(a/'巡检地图.html') and proof['version']==load(a/'回读.json')['version'] and not proof['remote']
    assert 'PASS 32 maps, 96 station captures, 9 camera views' in (a/'地图检测.log').read_text()
    assert atlas.render(a)==(a/'巡检地图.html').read_text()
    edges=edge_check.compare()
    assert edges==load(a/'K610.json') and sum(c['checked'] for c in edges['cases'])==27514
    assert [c['first_command_change_ms'] for c in edges['cases']]==[None,17200,17200]
    assert [f['six_r'] for f in edges['cases'][0]['events']]==[11,10,10]
    orders=read(a/'巡检/工单.csv')
    assert Counter(r['proposal'] for r in orders)=={'hybrid':16,'gpt':16}
    assert [r['site'] for r in orders if r['approved']=='0']==['K610']
    assert all(r['qualified']=='1' and r['device']=='0' and r['unknown']=='0' for r in orders)
    summary=load(a/'巡检/摘要.json')
    assert [summary[k] for k in ('complete','approved','approvals','exact_frames','physics_steps','restarts')]==[32,31,96,280624,28260800,32]
    for k,goal in [('完成','COMPLETED'),('冲突','REVIEW')]:
        t,v=[load(a/'调度'/(p+k+'.json')) for p in ('重放','重算')]
        assert v['results']==t['results'] and v['state']==t['state']==goal
        assert v['candidate']=='rerun' and t['candidate']=='archived'
        for case in [t,v]:
            assert not case.get('error') and not case['device'] and not case['authorized'] and not case['service']
            assert case['baseline']==case['stress']=='archived' and case['delays_ms']==[0,4,5.5]
            assert case['simulation'] and case['pending']==(['K603'] if k=='冲突' else [])
            assert [q['site'] for q in case['results']]==(['K610'] if k=='冲突' else ['K603','K615'])
            if k=='冲突':assert case['results'][0]['rejected']=='base'
            for r in case['results']:
                order,=[o for o in orders if o['site']==r['site']]
                assert all(order[key]==r[key] for key in ('trace','rgb','proposal'))
    assert grid.load(a/'标定')==((4,0),(4,0),(4,1))
    assert len(read(a/'标定/搜索.csv'))==40
    with TemporaryDirectory() as folder:
        root=Path(folder)
        join.run(a,a.parent/'echo/正式',root/'对照')
        for f in (root/'对照').iterdir():assert sha(f)==sha(a/'对照'/f.name)
        for key in lens.SOURCES:
            src=(a if key.startswith('整段') else a.parent)/key
            (root/key).parent.mkdir(parents=True,exist_ok=True)
            (root/key).write_bytes(src.read_bytes())
        assert lens.render(root)==(a/'驱动分离.html').read_text()
    macro=join.trajectory(a)
    for name,wave,wheel in [('C_rest',.34822,1.11695),('D',.44337,2.48988)]:
        base,pure,filtered=[r for r in macro if r['group_id']==name]
        assert base['wave']>pure['wave']<filtered['wave']
        assert round(pure['wave'],5)==wave and round(pure['wheel_rmse'],5)==wheel
    axes=read(a/'整段/关节.csv')
    assert len(set((r['clip'],r['lag'],r['tau'],r['axis']) for r in axes))==len(axes)==576
    assert sum(bool(r['direct_ns']) and int(r['direct_ns'])<=int(r['applied_ns']) for r in read(a/'分离/单轮.csv'))==0
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert one("count(*),sum(approved),sum(qualified),sum(approvals),count(distinct shape) from ip_patrol")== (32,31,32,96,32)
        assert one("count(*),count(photo),sum(approved) from ip_visits")== (96,96,96)
        assert one("site,rejected from ip_patrol where approved=0")== ('K610','base')
        assert one("count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm) from station_worlds")== (500,500,500,500)
        for label,n in [('register',12726),('optic',963),('windows',19089),('axes',576),('frames',977),('echo',6363),('free',36)]:
            assert one("count(*) from ip_"+label)==(n,)
    return dict(layouts=500,compared=32,passed_all=31,checks=96,events=6363,intervals=963,queue_runs=4,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'重算.log').read_text().strip().endswith('MATCH 20 settings, 6363 events, 36 trajectories and matched frames')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==62 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==160995+rec['new_paths'] and rec['restored_trees']==49 and rec['rebuilt_pages']==32
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(62,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['impulse_page']==sha(a/'驱动分离.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['agent']['atlas_sha256']==sha(a/'巡检地图.html')
    assert obj['latest']['distinct_environments']==500 and obj['latest']['all_pass']==31
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3825,old=3825,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['impulse_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
