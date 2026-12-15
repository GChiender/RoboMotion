"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_coasting'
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
    assert len(cases)==180 and sum(list(cases.values())[:172])==2609
    for group in ['inspect','brake','vision','change','clock','view','queue']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_coasting/'+group]>0
    return cases


def local():
    assert (a/'recomputed.log').read_text().endswith('MATCH check\n')
    d=[json.loads(line) for line in (a/'dispatch.log').read_text().splitlines()]
    routes=read(a/'汇总/调度.csv')
    assert len(routes)==32 and len(d)==35 and all(row['result']=='REVIEW' and not row['device'] and not row['started'] for row in d)
    assert [r['reason'] for r in d[-3:]]==['HOME_HEADING','HOME_POSITION','UNKNOWN']
    for row,s in zip(routes,d[:32],strict=True):
        assert (row['site'],row['decision'],int(row['tests']),int(row['passed']))==(s['site'],s['reason'],s['cases'],s['passed'])
    assert [r['site'] for r in d if r['reason']=='UNMARKED']==['U801','U809','U817','U825']
    assert sum(r['reason']=='EMPTY_ONLY' for r in d)==28
    for case,rc in [('clear',0),('right',3)]:
        record=load_last(a/('one-'+case+'.log'))
        assert record['site']=='U801' and record['case']==case and record['simulation_only'] and not record['device']
        assert record['trace']==sha(Path(record['evidence'])) and record['passed']==(rc==0)
        assert int((a/('one-'+case+'.rc')).read_text())==rc and record['signed']==3
    browser=[json.loads(x.split(' ',1)[1]) for x in (a.parent/'view/webkit.log').read_text().splitlines()]
    assert {r['width'] for r in browser}=={390,1320} and all(r['ok'] and not r['overflow'] and r['switched']==72 for r in browser)
    for case,status in [("nominal","COMPLETED"),("link","REVIEW")]:
        r=load(a/("agent-"+case+".log"))
        assert r["site"]=="U801" and not r["approved"] and not r["device"] and r["status"]==status and r["evidence_verified"]
    maps=[json.loads(x.split(" ",1)[1]) for x in (a/"atlas.log").read_text().splitlines()]
    assert len(maps)==2 and {r["width"] for r in maps}=={390,1320} and all(x["maps"]==352 and x["ok"] and x["overflow"]==0 for x in maps)
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for fields,table,where,expect in [
            ('count(*),count(distinct family),count(distinct grid_cm)','worlds','1',(352,107,352)),
            ('count(*),sum(chosen),sum(completed),sum(signed),sum(device)','runs','1',(190,155,171,570,0)),
            ('count(*),sum(chosen),sum(while_blocked),sum(while_review)','runs',"stage='holdout' AND strategy='long'",(56,48,0,0)),
            ('count(*),sum(abs(delta))','review',"stage='holdout'",(56,0)),
            ('min(overlap_ms),max(overlap_ms),sum(chosen)','runs',"phase='unmarked'",(27,54,0)),
            ('count(*),sum(panels),sum(device),sum(authorized)','queue','1',(64,96,0,0)),
            ('count(*),min(stop_ms),max(stop_ms)','queue',"status='REVIEW'",(32,740,740)),
            ('count(*),sum(sim_candidate)','dispatch','1',(32,0))]:
            actual=cx.execute(f'SELECT {fields} FROM coasting_{table} WHERE {where}').fetchone()
            assert actual==expect,(fields,table,actual)
    return True

def load_last(path):return json.loads(path.read_text().splitlines()[-1])

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==42 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==92939+rec['new_paths'] and rec['restored_trees']==29 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(42,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/停车复盘.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2609,old=2609,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['coasting_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
