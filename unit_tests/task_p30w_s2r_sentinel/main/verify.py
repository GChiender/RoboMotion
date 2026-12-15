"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_sentinel'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def local():
    lines=(a/'final.log').read_text().splitlines()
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
    assert len(cases)==147 and sum(cases.values())==2356
    for group in ['camera','sight','phase','view','sweepcheck']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    for name,tail in [('check-final','check'),('repeat','repeat'),('sweep-verified','sweep'),('unsweep','unsweep')]:
        assert (a/(name+'.log')).read_text().endswith('MATCH '+tail+'\n')
    assert (a/'site.log').read_text().splitlines()==['N417 avoid_plusW0 3','N411 avoid_minusW1500 0']
    assert len(read(a/'list.log'))==224 and (a/'study.log').read_text().count('DONE')==131
    rows={(r['layout'],r['site'],r['kind']):r for r in read(a/'核验/任务.csv')}
    assert len(rows)==152
    root=a/'巡检'
    plan=load(root/'设计.json')
    assert len(plan['jobs'])==131 and len(plan['schedule'])==184
    # Concurrent worker messages can interleave. Confirm each job against both structured receipts.
    receipts=load(root/'回执.json')
    for (s,k,g),receipt in zip(plan['jobs'],receipts,strict=True):
        assert (s,k,g)==(receipt['site'],receipt['kind'],receipt['arm'])
        assert receipt==load(root/k/g/(s+'-run.json'))
        row=rows['new',s,k]
        p=root/k/g
        assert row['trace']==sha(a/row['source'])==load(p/(s+'-run.json'))['record']['trace']
        assert row['pose']==sha(p/(s+'-body.npz'))
        assert row['gate_sha']==sha(p/(s+'-gate.json'))
        if row['reason']!='complete':assert int(row['post_review_nonzero'])==0
    sample=load(a/'抽查.json')
    assert len(sample)==8 and sum(not t['started'] for t in sample)==1
    for t in sample:
        k=('new',t['site'],t['kind'])
        if not t['started']:assert k not in rows and t['status']==3
        else:
            r=rows[k]
            assert int(r['accepted'])==int(t['status']==0)
            assert r['trace']==t['trace'] and r['pose']==t['pose'] and r['gate_sha']==t['gate']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for sql,expected in [
            ('SELECT count(*),sum(started),sum(device) FROM sentinel_cases',(184,131,0)),
            ('SELECT count(*),sum(strict),sum(all_still),sum(accepted),sum(overlap_ms>0) FROM sentinel_runs WHERE layout="new" AND target=1',(124,93,44,17,16)),
            ('SELECT count(*),sum(accepted) FROM sentinel_runs WHERE layout="new" AND target=0',(7,7)),
            ('SELECT count(*) FROM sentinel_runs WHERE layout="new" AND reason="hold_timeout"',(29,)),
            ('SELECT count(*) FROM sentinel_ticks',(105730,)),
            ('SELECT count(*) FROM sentinel_pairs_audit',(5301,)),
            ('SELECT count(*) FROM sentinel_axes WHERE absolute_latency_ms="unverified"',(38,)),
            ('SELECT count(*) FROM sentinel_routes WHERE verdict="REVIEW"',(8,))]:
            assert cx.execute(sql).fetchone()==expected,sql
    from s2r_sentinel.admission import check
    assert all(check(f'N41{i}','wide',True)==('no_route' if i==7 else 'short') for i in range(1,9))
    assert check('N411','wide',False)=='unavailable' and check('N999','wide',True)=='unverified'
    assert sha(a/'巡检提前量.html')=='84e1065a23569fd27c4a2a5cd9e9ac7ae246597d3bd430e68785936c50f98d66'
    r=load(a/'全类回读.json')
    assert not r['remote_uploaded'] and sha(Path(r['path']))==r['sha256']
    with db(Path(r['path'])) as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT count(*),count(distinct family),sum(done),sum(checks),sum(passed) FROM missions').fetchone()==(198,99,99,297,198)
        assert cx.execute('SELECT count(*) FROM files').fetchone()==(r['verified_files'],)
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==37 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==58844+rec['new_paths'] and rec['restored_trees']==24 and rec['rebuilt_pages']==14
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'巡检提前量.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(37,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2288,old=2288,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['sentinel_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
