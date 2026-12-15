"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_watch'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def local():
    lines=(a/'all.log').read_text().splitlines()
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
    assert len(cases)==129 and sum(cases.values())==2163
    for group in ['fit','time','pack','chart']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    assert (a/'check-final.log').read_text().endswith('MATCH check\n')
    for key,n in [('control',16),('watch',72),('match-fixed',24),('deeper-fixed',24)]:
        lines=(a/(key+'.log')).read_text().splitlines()
        assert sum(x.startswith('DONE ') for x in lines)==n and not any('FAILED' in x for x in lines)
    assert sorted((a/'site.log').read_text().splitlines())==['N411 open 3','N415 early 0']
    records=read(a/'核验/任务.csv')+read(a/'对时/任务.csv')
    k=lambda r:(r['site'],r['kind'],r['branch'])
    refs={k(r):r for r in records}
    assert len(refs)==len(records)==192
    status={k(r):int(r['joint_check']) for r in read(a/'调度复核.csv')}
    for r in records:
        assert status[k(r)]==int(int(r['passed']) and not float(r['high_ms']))
        if r['reason']!='complete':assert r['post_review_nonzero']=='0'
    examples=load(a/'抽查.json')
    assert len(examples)==12
    for test in examples:
        row=test['row']
        assert test['offline'] and test['match'] and row==refs[k(row)]
        assert test['status']==(0 if status[k(row)] else 3)
    proof=load(a/'时序复跑.json')
    for file,h in proof['files'].items():assert sha(u/file)==h
    assert len(proof['runs'])==len({k(r) for r in proof['runs']})==120
    for r in proof['runs']:
        ref=refs[k(r)]
        assert r['gate']==ref['gate_sha'] and r['trace']==ref['trace'] and r['body']==ref['pose']
        p=a/r['branch']/r['kind']/'lookout'
        assert sha(p/(r['site']+'-gate.json'))==r['gate']
        for key,value in load(p/(r['site']+'-run.json'))['record'].items():assert r[key]==value
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for sql,values in [
            ('select count(*),count(distinct grid_cm),count(distinct family) from n_sites',(224,224,99)),
            ("select count(*),sum(strict),sum(passed),sum(high_ms>0),sum(overlap_ms>0),sum(gap_mm<=0) from watch_runs where branch='watch' and target=1",(56,49,24,39,26,0)),
            ("select count(*),sum(strict),sum(gap_mm<=0),sum(passed),sum(signed) from watch_shift",(48,48,36,0,144)),
            ("select count(*),sum(joint_check),sum(completed) from watch_verdict where branch='watch'",(72,27,65)),
            ("select count(*) from watch_routes where simulation_status='REVIEW' and device_enabled=0",(8,)),
            ("select count(*),sum(strict),sum(post_review_nonzero) from watch_runs where reason!='complete'",(16,0,0)),
            ("select count(*) from watch_risk",(130,))]:
            assert cx.execute(sql).fetchone()==values,sql
    assert sha(a/'候位复盘.html')=='175c69b96d1652b504a59532690147ac08ff645346aa98e41b06d5400d8ec52d'
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==34 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==49234+rec['new_paths'] and rec['restored_trees']==21 and rec['rebuilt_pages']==11
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'候位复盘.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(34,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=86,old=2077,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['watch_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
