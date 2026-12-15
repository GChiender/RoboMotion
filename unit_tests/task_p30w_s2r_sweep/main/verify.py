"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_sweep'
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
    assert len(cases)==165 and sum(cases.values())==2546
    for group in ['clock','envelope','eyes','seeded','atlas','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    for name,tail in [('check-final','check'),('repeat','repeat')]:
        assert (a/(name+'.log')).read_text().endswith('MATCH '+tail+'\n')
    dispatch=[json.loads(x) for x in (a/'dispatch.log').read_text().splitlines()]
    routes=read(a/'汇总/路线.csv')
    assert len(dispatch)==35 and len(routes)==32
    assert all(not r['device'] and not r['started'] for r in dispatch)
    assert [r['reason'] for r in dispatch[-3:]]==['HOME_HEADING','HOME_POSITION','UNKNOWN']
    assert all((d['site'],d['reason'],d['result'])==(r['site'],r['decision'],r['result']) for d,r in zip(dispatch[:32],routes,strict=True))
    idx=read(a.parent/'atlas/目录.csv')
    assert len(idx)==len({v['grid_cm'] for v in idx})==288 and len({v['family'] for v in idx})==107
    for path,folder,checks,count,denials in [(a,'原带','原带核验',32,0),(a,'宽带','宽带核验',224,0)]:
        rows={(r['site'],r['kind']):r for r in read(path/checks/'任务.csv')}
        assert len(rows)==count
        root=path/folder
        plan=load(root/'设计.json')
        assert len(plan['jobs'])==count and len(plan['rejected'])==denials
        for (s,k,g),receipt in zip(plan['jobs'],load(root/'回执.json'),strict=True):
            assert (s,k,g)==(receipt['site'],receipt['kind'],receipt['arm'])
            p=root/k/g
            assert receipt==load(p/(s+'-run.json'))
            row=rows[s,k]
            assert row['trace']==sha(path/row['source'])==receipt['record']['trace']
            assert row['pose']==sha(p/(s+'-body.npz'))
            assert row['gate_sha']==sha(p/(s+'-gate.json'))
            if row['reason']!='complete':assert int(row['post_review_nonzero'])==0
    for r in read(a/'汇总/路线.csv'):assert r['result']=='REVIEW' and int(r['device'])==0
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('select count(*),count(distinct family) from sweep_worlds').fetchone()==(288,107)
        assert cx.execute('select count(*),sum(started),sum(device) from sweep_cases').fetchone()==(256,256,0)
        assert cx.execute('select count(*),sum(approved) from sweep_routes').fetchone()==(32,0)
        assert cx.execute('select count(*) from sweep_pairs_review').fetchone()==(32,)
        assert cx.execute('select count(*),sum(valid) from sweep_forced where arm="real"').fetchone()==(6,3)
        assert cx.execute('select count(*) from sweep_seeded').fetchone()==(30,)
        assert cx.execute('select count(*),sum(strict),sum(chosen),sum(signed) from sweep_runs').fetchone()==(256,246,184,766)
        assert cx.execute("select count(*),sum(chosen),sum(episodes) from sweep_runs where phase='lane'").fetchone()==(128,122,0)
        assert cx.execute("select count(*),sum(chosen),sum(appearance_ms=entry_ms),min(deny_ms-entry_ms),max(deny_ms-entry_ms) from sweep_runs where phase='unmarked'").fetchone()==(64,0,64,20.,99.)
        assert cx.execute('select event,count(*),sum(still) from sweep_entries group by event order by 1').fetchall()==[(1,64,0),(2,64,64)]
    denied=read(a/'到点复核.csv')
    assert len(denied)==10 and all(float(r['margin_mm'])>0 and float(r['margin_deg'])<0 for r in denied)
    assert sum(r['site']=='S620' and int(r['step'])==25 for r in denied)==7
    view=load(a/'复盘回读.json')
    assert view['html']==sha(a.parent/'view/巡检复盘.html') and view['version']==load(a/'回读.json')['version']
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==40 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==79587+rec['new_paths'] and rec['restored_trees']==27 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(40,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2486,old=2486,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['sweep_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
