"""Confirm the complete batch, negative tests, verdicts and rebuilt catalog before handoff."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_passage'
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
    assert len(cases)==159 and sum(cases.values())==2486
    for group in ["ground","aim","optics","view"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    for name,tail in [('check-final','check'),('repeat','repeat')]:
        assert (a/(name+'.log')).read_text().endswith('MATCH '+tail+'\n')
    assert [json.loads(x)['reason'] for x in (a/'dispatch.log').read_text().splitlines()]==['UNMARKED','LANE','NO_ROUTE','UNKNOWN']
    idx=read(a/'list.log')
    assert len(idx)==len({v['grid_cm'] for v in idx})==256 and len({v['family'] for v in idx})==107
    phase=a.parent/'phase'
    for path,folder,checks,count,denials in [(a,'实验','核验',400,112),(a,'慢行','降速核验',80,0),(phase,'相位','核验',48,0)]:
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
        assert cx.execute('select count(*),count(distinct family) from refuge_worlds').fetchone()==(256,107)
        assert cx.execute('select count(*),sum(usable),sum(strict),sum(signed) from passage_runs').fetchone()==(480,161,452,1426)
        assert cx.execute('select count(*),sum(started),sum(device) from passage_cases').fetchone()==(592,480,0)
        assert cx.execute('select count(*),sum(connected),sum(approved) from passage_routes').fetchone()==(32,16,0)
        assert cx.execute('select count(*),sum(usable),sum(outside) from passage_runs where route="avoid" and phase="lane"').fetchone()==(64,56,56)
        assert cx.execute('select count(*),sum(within4) from passage_switch').fetchone()==(8,4)
        assert cx.execute('select count(*) from passage_comparison').fetchone()==(256,)
    snaps=[json.loads(x) for x in (a/'screen.log').read_text().splitlines() if x.startswith('{')]
    assert snaps==[dict(ok=True,total=400,denied=112,jumps=2056,shots=352,partial=44,dim=w) for w in (1320,390)]
    rec=load(phase/'回读.json')
    assert (phase/'复验.log').read_text().endswith('MATCH phase\n')
    assert sha(phase/'出现时刻备份.sqlite3')==rec['sha256'] and rec['remote_uploaded']==False
    with db(phase/'出现时刻备份.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('select count(*) from files').fetchone()==(rec['verified_files'],)
        assert cx.execute('select count(*),sum(before) from pairs').fetchone()==(32,24)
    dock=a.parent/'dock'
    rows=read(dock/'复核/未出发.csv')
    assert len(rows)==80 and sum(int(r['checks']) for r in rows)==62880
    assert sum(int(r['ticks']) for r in rows)==62800 and sum(int(r['executed']) for r in rows)==0
    assert all(r['proposal']=='HOME_HEADING' and r['device']=='0' for r in rows)
    assert (dock/'repeat.log').read_text().endswith('MATCH dock\n')
    return cases


def report():
    tests=local()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==39 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==66413+rec['new_paths'] and rec['restored_trees']==26 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'全长通道复盘.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(39,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2434,old=2434,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['passage_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',sum(local().values()))
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
