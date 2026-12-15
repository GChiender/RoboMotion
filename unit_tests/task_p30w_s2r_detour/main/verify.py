"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_detour'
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
    assert len(cases)==134 and sum(cases.values())==2228
    for group in ['drive','lead','kit','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    assert (a/'check-final.log').read_text().endswith('MATCH check\n')
    assert (a/'repeat.log').read_text().endswith('MATCH repeat\n')
    assert (a/'site.log').read_text().splitlines()==['N412 avoid later12 0','N417 avoid matched 3']
    assert len(read(a/'list.log'))==224 and sum(x.startswith('DONE ') for x in (a/'final.log').read_text().splitlines())==97
    plan=load(a/'复验/设计.json')
    assert len(plan['jobs'])==97 and len(plan['rejected'])==7
    controls=read(a/'核验/任务.csv')
    rows={(r['site'],r['kind']):r for r in controls}
    assert len(rows)==len(controls)==97
    for s,k,g in plan['jobs']:
        row=rows[s,k]
        p=a/'复验'/k/g
        assert row['trace']==sha(a/row['source'])==load(p/(s+'-run.json'))['record']['trace']
        assert row['pose']==sha(p/(s+'-body.npz'))
        assert row['gate_sha']==sha(p/(s+'-gate.json'))
        if not int(row['strict']):assert int(row['post_review_nonzero'])==0
    samples=load(a/'抽查.json')
    assert len(samples)==8 and sum(not t['launched'] for t in samples)==1
    for t in samples:
        s,k,g=t['key']
        if not t['launched']:
            assert t['key'] in plan['rejected'] and t['status']==3
        else:
            r=rows[s,k]
            assert int(r['joint'])==t['passed']==int(t['status']==0)
            assert r['trace']==t['trace'] and r['reason']==t['reason']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for sql,expected in [
            ('select count(*),count(distinct grid_cm),count(distinct family) from n_sites',(224,224,99)),
            ('select count(*),sum(strict),sum(joint),sum(high_ms>0),sum(overlap_ms>0),sum("intersect"),sum(reset_count),sum(steps),sum(outside) from detour_runs',(97,95,16,34,34,36,2,2116,2)),
            ('select count(*),sum(launched),sum(passed),sum(completed),sum(device) from detour_comparison',(104,97,16,95,0)),
            ('select count(*),sum(same),sum(same_physics) from detour_resets',(97,95,96)),
            ('select count(*),sum(route_exists),sum(simulated) from detour_map where width_cm=168',(224,145,0)),
            ('select count(*),sum(route_exists),sum(simulated) from detour_map where width_cm=200',(224,137,0)),
            ('select count(*),sum(gap_mm<=0) from detour_timings',(48,36))]:
            assert cx.execute(sql).fetchone()==expected,sql
        assert cx.execute("select site,branch from detour_routes where status='NEXT_OFFLINE_TEST' order by 1").fetchall()==[('N412','avoid'),('N414','around')]
        assert cx.execute("select branch,count(*),sum(completed),sum(passed),sum(conflict),sum(old_gap<=0) from detour_comparison where target and launched group by branch order by 1").fetchall()==[('around',21,20,7,0,19),('avoid',21,21,3,0,19),('broad',24,24,0,16,22),('front',24,24,0,20,22)]
    assert sha(a/'绕行复盘.html')=='01029e2339961c2328f6145b35fab8c959eaad21dd35832b0883a1f8eadfd679'
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==35 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==52538+rec['new_paths'] and rec['restored_trees']==22 and rec['rebuilt_pages']==12
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'绕行复盘.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(35,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=65,old=2163,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['detour_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
