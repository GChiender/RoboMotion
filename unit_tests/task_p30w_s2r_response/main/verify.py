"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_response'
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
    assert len(cases)==202 and sum(list(cases.values())[:197])==2838
    for group in ['cycle','drive','renew','chart']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_response/'+group]>0
    return cases


def local():
    for name,result in [('recomputed','simulate'),('check','check'),('periodic','periodic')]:
        assert (a/(name+'.log')).read_text().rstrip().endswith('MATCH '+result)
    browser=(a.parent/'chart/verify.log').read_text()
    for width in (320,390,768,1024,1440):
        assert f'PASS {width} 390 states, no page errors or external requests' in browser
    field=load(a/'全场复查.json')
    assert [field[k] for k in ('frames','gaps','complete_triples','inside','outside','post_prefix','hits','missed','false_alarm')]==[268062,3,1047,102,945,1027,1027,0,0]
    assert len(field['blocks'])==4 and sum(b['wheel_changed_at_each_repeat'] for b in field['blocks'])==1047
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('coasting_worlds','count(*),count(distinct family),count(distinct grid_cm)','1',(352,107,352)),
            ('lookahead_dispatch','count(*)',"decision='MOTION_REVIEW'",(4,)),
            ('prefix_verified_edges','count(*),sum(interval_4ms),sum(independent)','1',(9,3,0)),
            ('response_runs','count(*),sum(passed),count(distinct trial)','1',(135,0,27)),
            ('response_filter','count(*),sum(passed)','1',(60,0)),
            ('response_forecast','count(*),sum(passed)','1',(30,0)),
            ('response_transfer','count(*)','1',(2160,)),
            ('response_start','count(*)','1',(594,)),
            ('response_packets','count(*)','1',(232,)),
            ('response_inputs','sum(states)','1',(59450,)),
            ('response_firmware','sum(n),sum(exact),sum(fixed_exact)',"arm='raw' AND step='all'",(5951,5805,2571)),
            ('response_firmware','sum(n),sum(exact)',"arm='raw' AND step='direct'",(79,76)),
            ('response_firmware','sum(n),sum(exact)',"arm!='raw' AND step='direct'",(158,0)),
            ('response_cadence','sum(paired),sum(exact_age),sum(false_alarm),sum(missed)',"arm='period'",(79,79,0,0)),
            ('response_reconciled','count(*),count(distinct site),count(distinct family),sum(review_frames),sum(id_matches)',"status='REVIEW' AND cursor=duplicate_cursor",(192,32,8,3072,3072)),
            ('response_reconciled','count(*)','permits or new_receipts or executions or device',(0,)),
            ('response_refusal','count(*),sum(blocked)','1',(1536,1536)),
            ('response_normal','count(*),sum(panels),sum(receipts)',"status='COMPLETED' AND device=0",(32,96,1017))]:
            actual=cx.execute(f'SELECT {fields} FROM {table} WHERE {where}').fetchone()
            assert actual==expected,(table,actual)
        for view in ('runs','short','filter','forecast','observed','reference'):
            pairs=cx.execute('SELECT DISTINCT source,digest FROM response_'+view).fetchall()
            assert pairs
            for path,digest in pairs:
                assert sha(a/path)==digest
        for arm,yaw,stop,leg,wheel in [('plain',5.197,1.784,.04741,2.293),('period',4.761,1.819,.04732,2.276)]:
            row=cx.execute("SELECT yaw,stop,leg,wheel FROM response_forecast WHERE series='D12' AND clock='aligned' AND arm=?",(arm,)).fetchone()
            assert all(abs(i-j)<tol for i,j,tol in zip(row,(yaw,stop,leg,wheel),(.00051,.00051,.000006,.00051))),row
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==46 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==102551+rec['new_paths'] and rec['restored_trees']==33 and rec['rebuilt_pages']==16
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(46,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'chart/正式/步频相位.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-2838,old=2838,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['response_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
