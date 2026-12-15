"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_crossing'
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
    assert len(cases)==214 and sum(list(cases.values())[:208])==2950
    for group in ['tread','hazard','vision','settle','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_crossing/'+group]>0
    return cases


def local():
    assert (a/'check.log').read_text().rstrip().endswith('MATCH check')
    log=(a.parent/'view/browser.log').read_text()
    for width in (320,390,768,1024,1440):
        assert str(width)+' { n: 96, pass: 59, complete: 93 }' in log
    prior=load(a/'回执/复跑.json')
    assert prior['repeats']==8 and prior['ack']==4742 and not prior['device']
    assert sha(a/'三维/回执.json')==prior['final']
    assert sha(a/'先导/回执.json')==prior['pilot']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        std="name='medium' and batch='standard'"
        for table,fields,where,expected in [
           ('approach3d_patrol','count(*),sum(complete),sum(ack),count(distinct trace)','device=0 and offline=1',(232,142,4742,196)),
           ('approach3d_patrol','sum(denied)',"reason like 'side_%'",(12,)),
           ('approach3d_patrol','count(*),sum(complete),sum(passed),sum(panels)',std,(96,93,59,288)),
           ('approach3d_patrol','count(*),sum(strict500),sum(passed),sum(old500)',std+" and kind!='avoid_clear'",(64,29,28,61)),
           ('approach3d_patrol','sum(body_overlap_ms>0),max(body_overlap_ms),sum(cmd_overlap_ms>0),max(cmd_overlap_ms),max(upstream_overlap_ms),max(enabled_overlap_ms)',std,(16,805,4,245,0,0)),
           ('approach3d_patrol','count(*),sum(complete),sum(passed)',"name='medium' and batch!='standard'",(24,24,15)),
           ('approach3d_patrol','count(*),min(original_entry_ms),min(entry_ms),min(body_fixed_ms),min(upstream_fixed_ms)',std+" and site='U826' and kind='avoid_left'",(1,6326,4995,-805,75)),
           ('approach3d_maps','count(*),max(nominal),sum(nominal_complete=3)',"status='REVIEW'",(32,2,31)),
           ('approach3d_agent','count(*),sum(fallback)',"provider='hybrid'",(184,180)),
           ('approach3d_photos','count(*),sum(correct),sum(ack)','1',(435,435,435)),
           ('approach3d_pair','count(*),sum(old500),sum(strict500),sum(passed),sum(baseline_pre)','1',(32,28,19,19,0)),
           ('approach3d_observed','count(*),min(first_ms),max(first_ms)','1',(88,230,230)),
           ('approach3d_stoptest','sum(base_reason="complete"),sum(reason="complete"),sum(passed)','1',(3,5,3)),
           ('approach3d_rank','trial','chosen',(6,)),
           ('approach3d_grip','count(*),sum(steps),sum(passed)','1',(46,1972800,0)),
           ('coasting_worlds','count(*),count(distinct family)','1',(352,107))]:
            result=cx.execute('SELECT '+fields+' FROM '+table+' WHERE '+where).fetchone()
            assert result==expected,(table,fields,result)
        for file,h in cx.execute('SELECT source,trace FROM approach3d_patrol UNION ALL SELECT source,digest FROM approach3d_photos'):
            assert sha(a/file)==h
        for s,reason,scr in [('U801','complete',1),('U812','drift_rotation',0),('U825','complete',0)]:
            info=json.loads((a/(s+'.log')).read_text().splitlines()[-1])
            assert info['reproduced'] and not info['device'] and not info['authorized']
            assert info['screen']==scr and info['reason']==reason
            assert cx.execute('SELECT trace FROM approach3d_patrol WHERE '+std+' AND site=? AND kind=?',
                   (s,info['case'])).fetchall()==[(info['trace'],)]
    return True
def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==48 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==103318+rec['new_paths'] and rec['restored_trees']==35 and rec['rebuilt_pages']==17
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(48,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/巡检预警.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2950,old=2950,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['crossing_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
