"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_stride'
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
    assert len(cases)==208 and sum(list(cases.values())[:202])==2892
    for group in ['slip','resume','view','optics','entry']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_stride/'+group]>0
    return cases


def local():
    for name in ['复跑','check']:
        mode='simulate' if name=='复跑' else 'check'
        assert (a/(name+'.log')).read_text().rstrip().endswith('MATCH '+mode)
    browser=(a.parent/'view/verify.log').read_text()
    for width in (320,390,768,1024,1440):
        assert f'PASS {width} 1152 states, no page errors or external requests' in browser
    demo=load(a/'单场.log')
    assert demo['status']=='REVIEW' and demo['pending']=='U801-pivot:P30W:1:0:15' and demo['restarts']==6
    isolated=load(a.parent/'resume/isolated.json')
    assert isolated['workers']==36 and isolated['frames']==210 and not isolated['authorized'] and not isolated['device']
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('coasting_worlds','count(*),count(distinct family),count(distinct grid_cm)','1',(352,107,352)),
            ('lookahead_dispatch','count(*)',"decision='MOTION_REVIEW'",(4,)),
            ('prefix_verified_edges','count(*),sum(interval_4ms),sum(independent)','1',(9,3,0)),
            ('stride_archive','count(*),sum(passed)','1',(263,0)),
            ('stride_runs','count(*),count(distinct trial)','1',(112,14)),
            ('stride_grip','count(*),count(distinct trial)','1',(144,24)),
            ('stride_starts','sum(stable),sum(prefix_hits),sum(prefix_n)',"series='D12'",(3,135,180)),
            ('stride_axes','count(*),count(distinct axis)','1',(2128,19)),
            ('stride_motor','count(*),count(distinct axis)','1',(2736,19)),
            ('stride_choice','trial','chosen',(0,)),
            ('stride_fit','trial','by_bound',(12,)),
            ('stride_fit','trial','by_motion',(9,)),
            ('stride_evidence','count(*),min(samples),max(samples)','1',(111,556,556)),
            ('stride_reconciled','count(*),count(distinct site),count(distinct family),sum(review_frames),sum(id_matches)',"status='REVIEW' and device=0",(192,32,8,6720,6720)),
            ('stride_reconciled','count(*)','permits or new_receipts or executions or device',(0,)),
            ('stride_ledger','count(*),sum(duplicates),sum(conflicts),sum(feedback_blocked),sum(permit),sum(probe_writes)',"status='REVIEW'",(1152,2304,1152,1152,0,0)),
            ('stride_flow','count(*)','1',(560,)),('stride_flow_links','count(*)','1',(556,)),
            ('stride_limits','sum(n),sum(at_limit),sum(high_rate_at_limit)',"series='D12' and mode='walk'",(8156,6831,6494)),
            ('stride_policy','count(*),sum(aligned)','1',(7,52)),
            ('stride_pieces','n,hits',"variant='from_two' and clock='board' and part='body'",(2612,2602)),
            ('stride_pieces','n,hits',"variant='original' and clock='board' and part='body'",(2612,2571)),
            ('stride_pieces','n,hits',"variant='from_two' and clock='board' and part='prefix'",(45,45)),
            ('stride_policy','min(lag_us),max(lag_us),count(*)','aligned=10',(1455,1480,3)),
            ('stride_edges','count(*)','lag_us=1450 and abs(error_ms)>9.9 and abs(error_ms)<10.1',(2,))]:
            actual=cx.execute(f'SELECT {fields} FROM {table} WHERE {where}').fetchone()
            assert actual==expected,(table,actual)
        for path,digest in cx.execute('SELECT source,digest FROM stride_archive'):
            assert sha(a/path)==digest
        for trial,expect in [(0,(5.18414,1.88235,.04703,2.2634,.11698)),(9,(3.2635,.8639,.0609,2.9338,.10703)),(12,(3.1455,.9449,.0606,2.9666,.10694))]:
            row=cx.execute("SELECT yaw,stop,leg,wheel,flow_xy FROM stride_evidence WHERE family='contact' AND lead=1750 AND trial=?",(trial,)).fetchone()
            assert all(abs(i-j)<.000055 for i,j in zip(row,expect)),row
        for name,ref in [('real',.097723),('sim',.000350665)]:
            val=cx.execute("SELECT pair_p50 FROM stride_contact WHERE series='D12' AND mode='walk' AND source=?",(name,)).fetchone()[0]
            assert abs(val-ref)<.000002
        for x in isolated['cases']:
            q="SELECT trace,pending FROM stride_reconciled WHERE site=? AND phase=? AND duration_ms=?"
            assert cx.execute(q,(x['site'],x['phase'],x['duration_ms'])).fetchall()==[(x['trace'],x['pending'])]
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==47 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==102993+rec['new_paths'] and rec['restored_trees']==34 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(47,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/巡检恢复.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2892,old=2892,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['stride_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
