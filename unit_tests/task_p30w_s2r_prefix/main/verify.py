"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_prefix'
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
    assert len(cases)==192 and sum(list(cases.values())[:187])==2733
    for group in ['past','edge','vision','panel']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_prefix/'+group]>0
    return cases


def local():
    assert (a/'recomputed.log').read_text().endswith('MATCH simulate\n')
    assert (a/'复盘回读.json').exists()
    browsers=[json.loads(v) for v in (a.parent/'panel/webkit.log').read_text().splitlines() if v.startswith('{')]
    assert {r['width'] for r in browsers}=={390,1320} and all(r['ok'] and
        (r['n'],r['axes'],r['stops'],r['missing'])==(330,6270,616,22) for r in browsers)
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('coasting_worlds','count(*),count(distinct family),count(distinct grid_cm)','1',(352,107,352)),
            ('lookahead_dispatch','count(*)',"decision='MOTION_REVIEW'",(4,)),
            ('prefix_runs','count(*),count(distinct branch),count(distinct series)','1',(66,11,6)),
            ('prefix_segments','count(*),min(duration_s),max(duration_s),sum(changed_target_ids),sum(raw_disagreement)','1',(11,52.2,52.2,0,0)),
            ('prefix_verified_edges','count(*),sum(interval_4ms),sum(independent)','1',(9,3,0)),
            ('prefix_paired','count(*),sum(independent)',"real_status='estimated'",(21,0)),
            ('prefix_windows','count(*),sum(passed)',"window='total'",(66,0)),
            ('prefix_clocks','count(*),sum(shift!=0),sum(used=0)','1',(11916,762,792)),
            ('prefix_counts','hold,[between],independent,exact',"series='unique'",(3603,1802,43,3603)),
            ('prefix_quiet','sum(valid),sum(total)','1',(29,30)),
            ('prefix_stops','count(*)',"phase='settle' AND status='command'",(22,)),
            ('prefix_heading','count(*)','1',(187,))]:
            actual=cx.execute(f'SELECT {fields} FROM {table} WHERE {where}').fetchone()
            assert actual==expected,(table,actual)
        for view in ('runs','segments'):
            for path,digest in cx.execute('SELECT source,digest FROM prefix_'+view):
                assert sha(a/path)==digest
        for series,key,expected in [('D1','sr9',.03596),('D1','full',.01520),('D2','sr9',.03839),('D2','full',.01190)]:
            actual=cx.execute("SELECT leg FROM prefix_windows WHERE series=? AND branch=? AND window='opening'",(series,key)).fetchone()
            assert abs(actual[0]-expected)<.000006
        for key,err,wheel in [('sr9',-8.76074,2.2490),('full',-8.19390,2.2932)]:
            actual=cx.execute("SELECT final_yaw,wheel FROM prefix_segments JOIN prefix_long_windows USING(branch) WHERE series='D12' AND branch=? AND window='total'",(key,)).fetchone()
            assert abs(actual[0]-err)<.00001 and abs(actual[1]-wheel)<.00006
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==44 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==101911+rec['new_paths'] and rec['restored_trees']==31 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(44,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'panel/初态对照.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2733,old=2733,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['prefix_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
