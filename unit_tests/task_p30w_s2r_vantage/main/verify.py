"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_vantage'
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
    assert len(cases)==140 and sum(cases.values())==2288
    for group in ['contact','timing','vision','view','budget']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    assert (a/'check-final.log').read_text().endswith('MATCH check\n')
    assert (a/'site.log').read_text().splitlines()==['N417 both avoid_matched 3','N412 both around_later12 0']
    assert len(read(a/'list.log'))==224 and sum(x.startswith('DONE ') for x in (a/'study.log').read_text().splitlines())==161
    rows={(r['layout'],r['site'],r['kind']):r for r in read(a/'核验/任务.csv')}
    assert len(rows)==210
    total=0
    for v,n in [('shift',49),('turn',49),('both',63)]:
        root=a/'路线'/v
        plan=load(root/'设计.json')
        assert len(plan['jobs'])==n and len(plan['rejected'])==n//7
        for s,k,g in plan['jobs']:
            row=rows[v,s,k]
            p=root/k/g
            assert row['trace']==sha(a/row['source'])==load(p/(s+'-run.json'))['record']['trace']
            assert row['pose']==sha(p/(s+'-body.npz'))
            assert row['gate_sha']==sha(p/(s+'-gate.json'))
            if row['reason']!='complete':assert int(row['post_review_nonzero'])==0
            total+=int(row['passed'])
    sample=load(a/'抽查.json')
    assert len(sample)==8 and sum(not t['started'] for t in sample)==1
    for t in sample:
        k=(t['layout'],t['site'],t['kind'])
        if not t['started']:assert k not in rows and t['status']==3
        else:
            r=rows[k]
            assert int(r['passed'])==int(t['status']==0)
            assert r['trace']==t['trace'] and r['pose']==t['pose'] and r['gate_sha']==t['gate']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for sql,expected in [
            ('select count(*),count(distinct grid_cm),count(distinct family) from n_sites',(224,224,99)),
            ('select count(*),sum(started),sum(device),count(path) from vantage_comparison',(240,210,0,210)),
            ("select count(*),sum(started),sum(passed) from vantage_comparison where layout!='old'",(184,161,total)),
            ('SELECT count(*),sum(exec_ms),sum(until_sample_ms),sum(after_sample_ms) from vantage_causes WHERE "group" IN ("avoid","around")',(2,1056,356,700)),
            ('select count(*),sum(continuous) from vantage_vision where profile="sim"',(2,42)),
            ('select count(*) from vantage_model where given=0',(64,))]:
            assert cx.execute(sql).fetchone()==expected,sql
    assert load(a.parent/'view/summary.json')['sha256']==sha(a/'观察站复盘.html')
    assert (a.parent/'budget/verify.log').read_text().endswith('MATCH budget\n')
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==36 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==54926+rec['new_paths'] and rec['restored_trees']==23 and rec['rebuilt_pages']==13
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'观察站复盘.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(36,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=60,old=2228,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['vantage_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
