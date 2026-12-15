"""Read-only final evidence checks. Run from the worktree root with the simulation Python."""
import csv,sys,json,sqlite3,re,hashlib
from contextlib import closing
from pathlib import Path
from collections import Counter
a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_blind'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))
def original():
    lines=(a/'regression-final.log').read_text().splitlines()
    cases={}
    for i in range(0,len(lines),4):
        label,d=lines[i].split()
        path=Path(d)
        meta=load(path/'run.json')
        rows=(path/'stderr.log').read_text().splitlines()
        assert rows[-1]=='OK' and meta['phase']=='regression' and meta['returncode']==0
        assert label not in cases and rows[-3].split()[1]==lines[i+1].split()[1]
        cases[label]=int(rows[-3].split()[1])
    new=sum(n for label,n in cases.items() if label.startswith('task_p30w_s2r_blind/'))
    assert list(cases)==(a/'suites.txt').read_text().splitlines()
    assert (len(cases),sum(cases.values()),new)==(124,2077,92)
    for name,tag in [('run',144),('extension',144)]:
        lines=(a/(name+'.log')).read_text().splitlines()
        assert sum(row.startswith('DONE ') for row in lines)==tag and not any('FAILED' in row for row in lines)
    assert (a/'launch.log').read_text().splitlines()==['entry 3','bay 0']
    assert (a/'check-final.log').read_text().endswith('MATCH check\n')
    assert (a/'images.log').read_text().endswith('MATCH images\n')
    rows=read(a/'核验/任务.csv')
    flat={(v['site'],v['home_x'],v['kind'],v['arm']):v for v in rows}
    assert len(rows)==len(flat)==288
    repeats=load(a/'抽查.json')
    assert len(repeats)==len({tuple(k['case']) for k in repeats})==12
    for check in repeats:
        r=check['row']
        assert check['match'] and check['offline'] and check['exit_status']==(0 if r['before_entry']=='1' else 3)
        assert flat[r['site'],r['home_x'],r['kind'],r['arm']]==r
        assert r['trace']==check['proof']['record']['trace'] and r['pose']==check['proof']['pose']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        statements=re.search('~~~sql(.*?)~~~',(u/'README.md').read_text(),re.S).group(1).strip().rstrip(';').split(';')
        for query,n in zip(statements,[16,15,76,2],strict=True):assert len(cx.execute(query).fetchall())==n
        for sql,v in [
          ('SELECT count(*),sum(strict),sum(clean),sum(before_entry),sum(signed),sum(steps),count(distinct trace),sum(overlap_ms>0),sum(gap_mm<=0) FROM blind_runs',(288,273,100,87,819,5163,213,150,75)),
          ('SELECT count(*),sum(before_entry),sum(episodes),sum(missed) FROM blind_runs WHERE target=1',(192,7,384,0)),
          ("SELECT count(*),sum(entry_mm<=0),sum(bay_mm<=0),round(min(bay_mm),3),sum(bay_ok),sum(bay_overlap>0),sum(bay_complete) FROM blind_bay WHERE arm='lookout' AND kind NOT IN ('wall','clear')",(40,21,0,66.963,6,23,33)),
          ('SELECT count(*),sum(request),sum(permit),sum(cmd),sum(possible_clear_ms=2000) FROM blind_latch',(15,0,0,0,3)),
          ('SELECT count(*),sum(strict) FROM blind_steps',(5163,5163)),
          ('SELECT count(*),sum(signed) FROM blind_stations',(819,819)),
          ('SELECT count(*) FROM blind_ticks',(148990,)),
          ("SELECT count(*),sum(added),sum(usable*added) FROM blind_real",(10602,228,0)),
          ('SELECT count(*),sum(logical_equal),sum(byte_equal),sum(refs) FROM blind_sqlite_files',(31,31,0,1196)),
          ('SELECT count(*),sum(early_messages>0),sum(permits_early),sum(permits_full) FROM blind_gates',(40,40,0,0)),
          ("SELECT count(*),sum(worst_ns>=0) FROM blind_limits WHERE source='rx'",(1508,91)),
          ('SELECT count(*),count(distinct grid_cm),count(distinct family) FROM n_sites',(224,224,99))]:
            assert cx.execute(sql).fetchone()==v,sql
    for group in ('board','rear','clock','cold'):
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
    assert sha(a/'盲口观察.html')==sha(a.parent/'board/入口对照.html')
    print('verified offline runs, tables, screenshots and tests',file=sys.stderr)
    return cases
def report():
    tests=original()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==33 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==49234 and rec['restored_trees']==20 and rec['rebuilt_pages']==10
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['html_sha256']==sha(a/'盲口观察.html')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(3630,2256983992)
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(33,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    objective=load(u/'项目目标.json')
    assert objective['scope']=='simulation_only' and not objective['deployment_authorized'] and objective['status']=='in_progress'
    data=dict(device=objective['device'],simulation_only=True,tests=2077,automated_suite_count=124,
        new=92,old=1985,passed=2077,failed=0,errors=0,skipped=0,pass_rate=1.,tests_passed=tests,
        verification=objective['evaluation']['blind_20261212'],restored=rec,inventory=inv,
        evidence=load(a.parent/'cold/正式/回读.json'),limitations=objective['limits'][-3:])
    return data
if __name__=='__main__':
    if sys.argv[1:]==['local']:original()
    else:print(json.dumps(report(),ensure_ascii=False,indent=2))
