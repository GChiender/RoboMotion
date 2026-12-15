"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_lookahead'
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
    assert len(cases)==187 and sum(list(cases.values())[:180])==2683
    for group in ['phase','last','optic','window','link','reconcile']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_lookahead/'+group]>0
    return cases


def local():
    assert (a/'recomputed.log').read_text().endswith('MATCH check\n')
    d=[json.loads(line) for line in (a/'dispatch.log').read_text().splitlines()]
    routes=read(a/'汇总/调度.csv')
    assert len(routes)==4 and len(d)==7 and all(row['status']=='REVIEW' and not row['authorized'] and not row['device'] and not row['started'] for row in d)
    assert [r['reason'] for r in d[-3:]]==['POSE','UNREGISTERED','INVALID']
    for row,s in zip(routes,d[:4],strict=True):
        assert (row['site'],row['decision'],int(row['runs']),int(row['passed']))==(s['site'],s['reason'],s['verified'],s['passed'])
    assert [r['site'] for r in d if r['reason']=='MOTION_REVIEW']==['U801','U809','U817','U825']
    for clock,site,success in [('original','U801',True),('9961','U809',False)]:
        record=load_last(a/('one-'+clock+'.log'))
        assert record['site']==site and record['case']=='right' and not record['authorized'] and not record['device']
        assert record['clock']==clock and record['motion_pass']==success and not record['clean_pre500']
        assert int((a/('one-'+clock+'.rc')).read_text())==3 and record['signed']==3
        row,=[k for k in read(a/'汇总/总表.csv') if k['trace']==record['trace'] and k['site']==site and k['kind']=='avoid_right' and k['batch'] in ('original','9961-wait') and k['strategy'] in ('split','wait')]
        assert record['trace']==sha(a/row['source'])
    browser=load(a.parent/'window/summary.json')
    assert browser['widths']==[390,1320] and browser['tested']==432 and browser['windows']==10
    for i,case in enumerate(['nominal','outbound','pivot','home']):
        r=load_last(a/("agent-"+case+".log"))
        assert r["site"]=="U801" and not r["authorized"] and not r["device"] and r["status"]==("REVIEW" if i else "COMPLETED")
        assert r['panels']==(i or 3) and int((a/("agent-"+case+".rc")).read_text())==(3 if i else 0)
        row,=[k for k in read(a.parent/'link/正式/明细.csv') if k['site']=='U801' and k['case']==case]
        assert row['raw_sha256']==r['trace']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for fields,table,where,expect in [
            ('count(*),count(distinct family),count(distinct grid_cm)','coasting_worlds','1',(352,107,352)),
            ('count(*),sum(chosen),sum(strict_both),sum(all_layers_500),sum(completed),sum(signed),sum(device)','lookahead_runs','1',(156,90,83,76,138,414,0)),
            ('count(*),sum(chosen),sum(strict_both),sum(all_layers_500),max(overlap_ms)','lookahead_runs',"branch_id='split' AND phase='unmarked'",(8,8,4,0,0)),
            ('count(*),sum(chosen),sum(strict_both),sum(all_layers_500),max(overlap_ms)','lookahead_runs',"branch_id='held_wait' AND phase='unmarked'",(24,4,2,0,99)),
            ('count(*),sum(device),sum(authorized)','lookahead_queue','1',(128,0,0)),
            ('count(*),min(stop_ms),max(stop_ms)','lookahead_ledger','1',(96,720,780)),
            ('count(*)','lookahead_dispatch',"decision='MOTION_REVIEW'",(4,))]:
            actual=cx.execute(f'SELECT {fields} FROM {table} WHERE {where}').fetchone()
            assert actual==expect,(fields,table,actual)
        for key,n in dict(seed=10,phase=288,axes=315,inference=352,initial=24,quiet=10,refused=288,frames=5301,comparison=148,switches=56,receipts=288).items():
            assert cx.execute(f'SELECT count(*) FROM lookahead_{key}').fetchone()==(n,)
    return True

def load_last(path):return json.loads(path.read_text().splitlines()[-1])

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==43 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==97899+rec['new_paths'] and rec['restored_trees']==30 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(43,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'window/窗口复盘.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2683,old=2683,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['lookahead_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
