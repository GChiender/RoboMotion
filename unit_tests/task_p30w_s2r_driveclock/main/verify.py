"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_driveclock'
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
    assert len(cases)==285 and sum(list(cases.values())[:280])==3765
    for group in ["spec","admit","view","patrol"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_driveclock/'+group]>0
    return cases



def local():
    from s2r_driveclock import board,context
    from s2r_driveclock.steps import compare
    from s2r_driveclock.calibrate import pick
    from statistics import mean
    assert __debug__ and a==context.HERE and sha(a/'调度摘要.sha256')==context.EVIDENCE
    assert (a/'轮驱时序.html').read_text()==board.render(a)
    proof=load(a/'地图回读.json')
    assert proof['viewer']==sha(a/'巡检地图.html') and proof['version']==load(a/'回读.json')['version'] and not proof['remote']
    assert 'PASS 32 maps, 96 station captures' in (a/'地图检测.log').read_text()
    checks=load(a/'因果复核/复核摘要.json')
    assert checks['posthoc_cost_minimum_ms']==0 and checks['clock']['delay']['within_early']==307
    assert checks['clock']['delay']['early']==901 and checks['clock']['base']['early']==19
    for k,goal in [('完成','COMPLETED'),('冲突','REVIEW')]:
        t,v=[load(a/'调度'/(p+k+'.json')) for p in ('重放','重算')]
        assert v['results']==t['results'] and v['state']==t['state']==goal
        assert v['pressure']=='rerun' and t['pressure']=='archived' and v['baseline']=='archived'
        for case in [t,v]:
            assert not case.get('error') and not case['device'] and not case['authorized']
            assert case['simulation'] and case['pending']==(['K603'] if k=='冲突' else [])
            assert [q['site'] for q in case['results']]==(['K610'] if k=='冲突' else ['K603','K615'])
    rows=read(a/'验证/阶跃.csv')
    motions=read(a/'验证/轴表.csv')
    report=load(a/'验证/汇总.json')
    for field in ['motion','target']:
        errors=[abs(float(r['real_'+field+'_ms'])-float(r['sim_'+field+'_ms'])) for r in motions]
        assert round(mean(errors),2)==(98.19 if field=='motion' else .50)
    assert len(rows)==2437 and sum(int(r['null']) for r in rows)==478
    common=[r for r in rows if all(r[k+'_ms'] for k in ('real','base','delay'))]
    assert len(common)==1816
    for k in ('base','delay'):
        disp=[]
        for r in common:
            x,y=[tuple(float(r[name+suffix]) for suffix in ('_lo','_ms','_confirm')) for name in ('real',k)]
            d=compare(x,y)
            assert d[3]==r[k+'_screen'] and d[0]==float(r[k+'_diff'])
            disp.append(abs(d[0]))
        assert mean(disp)==report[k+'_mae_ms']
    fit=read(a/'迁移/标定.csv')
    assert pick([dict(clip=t['clip'],lag=float(t['lag']),events=int(t['events']),cost=float(t['cost'])) for t in fit])==2
    assert sha(a/'迁移/标定.csv')==load(a/'迁移/冻结.json')['fit_sha']
    runs=read(a/'整段/整段.csv')
    assert len(set((r['clip'],r['lag']) for r in runs))==len(runs)==36
    for lag,rate,miss in [('0',2.563,161),('2',2.500,217)]:
        d=[r for r in runs if r['clip'].startswith('D') and r['lag']==lag]
        assert len(d)==4 and round(mean(float(r['wheel_rmse']) for r in d),3)==rate
        assert miss==sum(int(r['missed']) for r in read(a/'迁移/对照.csv') if r['clip'].startswith('D') and r['lag']==lag)
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert one("count(*),sum(both_pass),sum(qualified_5_5),sum(approvals_5_5) from dc_patrol")== (32,31,32,96)
        assert one("count(*),count(photo) from dc_visits")== (96,96)
        assert one("count(*) from dc_patrol where state='REVIEW'")== (1,)
        assert one("site from dc_patrol where both_pass=0")== ('K610',)
        assert one("count(*),sum(offline) from dc_orders")== (32,32)
        assert one("count(*),sum(candidate),sum(eligible) from dc_admit")== (4,4,0)
        assert one("count(*) from dc_evidence")== (2437,)
        assert one("count(*),count(distinct site),count(distinct shape_sha256) from station_worlds")== (500,500,500)
        assert one("count(*) from dc_transfer")== (20,)
    return dict(layouts=500,compared=32,passed_both=31,checks=96,steps=2437,queue_runs=4,device=False)

def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'重算.log').read_text().strip().endswith('MATCH 8 clips, 4 further turns, frozen fit and continuous rollouts')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==61 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==159738+rec['new_paths'] and rec['restored_trees']==48 and rec['rebuilt_pages']==31
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(61,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['driveclock_page']==sha(a/'轮驱时序.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3765,old=3765,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['driveclock_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
