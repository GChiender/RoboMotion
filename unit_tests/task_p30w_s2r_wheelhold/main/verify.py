"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_wheelhold'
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
    assert len(cases)==276 and sum(list(cases.values())[:272])==3660
    for group in ["encoder","mitplant","witness"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_wheelhold/'+group]>0
    return cases


def local():
    import tempfile
    from s2r_wheelhold import audit,atlas,dispatch,roll
    from s2r_wheelhold import routes
    assert routes.render()==(a/"巡检地图.md").read_text()
    assert __debug__ and a==roll.HERE and sha(roll.OLD/'SHA256SUMS')==roll.PIN
    for g in ('encoder','mitplant','witness'):
        assert (a/f'复算{g}.log').read_text().strip().splitlines()[-1].startswith('MATCH '+g)
    assert (a.parent/'witness/resume.log').read_text().strip().endswith('MATCH witness 32 legacy / 4 pairs / 96 crossings / 8 physical')
    assert (a/'运动重算.log').read_text().strip().endswith('MATCH motion')
    assert (a/'浏览器.log').read_text().splitlines()==[f'MATCH {w} 204 36' for w in (1440,390,820,320)]
    assert atlas.render(atlas.data(a/'校验'))==(a/'轮速保持.html').read_text()
    for log in ('设计','方向冻结','变速','巡检'):
        for line in (a/(log+'.sha256')).read_text().splitlines():
            h,path=line.split('  ',1)
            assert sha(Path(path))==h,path
    assert load(a/'校验/冻结.json')['selected']=='loss075_firm'
    assert load(a/'校验/变速/冻结.json')['selected']=='C05_v100'
    assert sha(a/'对照/巡检.csv')==dispatch.REGISTER
    for name,sites,state,early in [('正常',['K601','K614'],'COMPLETED',0),('拒签',['K603','K614'],'REVIEW',320),
            ('时序',['K615','K614'],'REVIEW',520),('视觉',['K610','K614'],'REVIEW',0)]:
        q=dispatch.queue(sites,dispatch.review)
        assert q['state']==state and not q['authorized'] and not q['device']
        assert q['pending']==([] if state=='COMPLETED' else ['K614'])
        assert dict(q,mode='replay-queue')==load(a/(name+'.json'))
        assert dict(q,mode='dispatch')==load(a/('重跑'+name+'.json'))
        assert q['results'][0]['timing'][1]['early_ms']==early
        if name=='视觉':
            r=q['results'][0]
            assert (r['unknown'],r['restarts'],r['completed'],r['qualified'])==(3,2,1,0)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'对照'
        audit.compare(a/'回场',out,8,'audit')
        assert {p.name:sha(p) for p in out.iterdir()}=={p.name:sha(p) for p in (a/'对照').iterdir()}
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('SELECT '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct site),count(distinct shape_sha256),count(distinct grid_cm),count(distinct family) FROM station_worlds')==(500,500,500,500,115)
        assert one('count(*),sum(qualified),sum(complete),sum(panels),sum(exact_frames),sum(unknown),sum(steps),sum(device) from wh_patrol')==(42,39,40,122,361460,3,36406400,0)
        assert one("count(*),sum(qualified),sum(complete),sum(panels) from wh_patrol where arm='C05_v100'")==(32,29,30,92)
        assert one('count(*),sum(approved),min(delay_ms),max(delay_ms) from wh_gate')==(124,122,800,1400)
        assert one('count(*),sum(completion),sum(zero_commands) from wh_interlock')==(8,4,120)
        assert one('count(*),count(distinct arm) from wh_edges')==(2068,35)
        assert one('count(*),count(distinct clip) from wh_motion')==(12,4)
        assert one("sum(active),sum(hit),sum(misses),sum(same_first) from wh_motion where arm='C05_v100'")==(61,11,50,1)
        assert one("round(group_mae,2),within,uncertain,outside from wh_summary where arm='C05_v100' and split='all'")==(50.98,4,2,58)
        assert one("round(group_mae,2),within,uncertain,outside from wh_summary where arm='SR9' and split='all'")==(104.97,0,2,62)
    return dict(layouts=500,compared=32,qualified=29,contact_checks=124,queue_runs=4,device=False)
def report():
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):local()
    tests=suites()
    assert (a/'重评.log').read_text().strip().endswith('MATCH check 42 124')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==59 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==155866+rec['new_paths'] and rec['restored_trees']==46 and rec['rebuilt_pages']==29
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(59,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['wheelhold_page']==sha(a/'轮速保持.html')
    obj=load(u/'项目目标.json')
    assert obj['local_archive']['files']==rec['files'] and obj['local_archive']['sqlite']==rec['sqlite_sha256']
    assert obj['agent']['launcher']==str(u/'replay.sh')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3660,old=3660,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['wheelhold_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
