"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_pivot'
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
    assert len(cases)==197 and sum(list(cases.values())[:192])==2788
    for group in ['grip','rate','view','sight']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_pivot/'+group]>0
    return cases


def local():
    for name,result in [('recomputed','simulate'),('compare-replay','check'),('outage-replay','outage')]:
        assert (a/(name+'.log')).read_text().endswith('MATCH '+result+'\n')
    browser=(a.parent/'view/verify.log').read_text()
    for width in (320,390,768,1024,1440):
        assert f'PASS {width} 1536 states, no page errors or external requests' in browser
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('coasting_worlds','count(*),count(distinct family),count(distinct grid_cm)','1',(352,107,352)),
            ('lookahead_dispatch','count(*)',"decision='MOTION_REVIEW'",(4,)),
            ('prefix_verified_edges','count(*),sum(interval_4ms),sum(independent)','1',(9,3,0)),
            ('pivot_runs','count(*),sum(passed),sum(selected)','1',(135,0,5)),
            ('pivot_runs','sum(regressions),min(trial),max(trial)','selected',(23,15,15)),
            ('pivot_swaps','count(*),max(abs(momentum_error))<.001','1',(160,1)),
            ('pivot_events','count(*),count(distinct axis)','1',(2560,16)),
            ('pivot_impulse','count(*)','1',(640,)),
            ('pivot_combinations','count(*)','1',(512,)),
            ('pivot_effects','count(*)','1',(240,)),
            ('pivot_review','count(*),count(distinct site),count(distinct family),sum(permit),sum(executed),min(stop_ms),max(stop_ms),sum(before_rest),sum(offline_restart)',"adapter='missing' and duplicate_index=0 and cursor>0 and status='REVIEW'",(192,32,8,0,0,720,780,96,96)),
            ('pivot_review','count(*)','granted or authorized or device',(0,)),
            ('pivot_rates','count(*)','1',(14,))]:
            actual=cx.execute(f'SELECT {fields} FROM {table} WHERE {where}').fetchone()
            assert actual==expected,(table,actual)
        for view,root in [('runs',a),('swaps',a),('review',a),('rates',a.parent/'rate/正式')]:
            for path,digest in cx.execute('SELECT DISTINCT source,digest FROM pivot_'+view):
                assert sha(root/path)==digest
        for trial,yaw,stop,leg,wheel in [(0,5.19727,1.78416,.047408,2.29318),(15,2.99445,1.31869,.052473,2.44945)]:
            row=cx.execute("SELECT yaw,stop,leg,wheel FROM pivot_runs WHERE series='D12' AND trial=?",(trial,)).fetchone()
            assert all(abs(i-j)<.000006 for i,j in zip(row,(yaw,stop,leg,wheel)))
        for lead,err in [(0,1.2757),(100,2.2497),(300,3.7119)]:
            row=cx.execute("SELECT avg(abs_error) FROM pivot_swaps WHERE event LIKE 'D%' AND branch='full' AND kind='all' AND lead=?",(lead,)).fetchone()
            assert abs(row[0]-err)<.00006,row
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==45 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==102144+rec['new_paths'] and rec['restored_trees']==32 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(45,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/余转对照.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2788,old=2788,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['pivot_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
