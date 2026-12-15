"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_earlystop'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def suites():
    lines=(a/'regression-verified.log').read_text().splitlines()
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
    assert len(cases)==233 and sum(list(cases.values())[:227])==3146
    for group in ["coast","split","panel","turn",'view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_earlystop/'+group]>0
    return cases


def local():
    from s2r_earlystop import agent,grade,fleet,view
    groups=grade.GROUPS
    assert (a/'check.log').read_text().rstrip().endswith('MATCH check')
    assert len((a/'browser.log').read_text().splitlines())==5
    assert fleet.fleet()==load(a/'标准图.json')
    for g,n in groups.items():
        assert len(agent.read(g))==n and grade.plan(g)==load(a/g/'设计.json')
    assert sha(a.parent/'view/正式/面板复核.html')==hashlib.sha256(view.render(a).encode()).hexdigest()
    for f,v in load(a/'核验/配对.json')['files'].items():
        assert sha(a/'核验'/f)==v
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('worlds','count(*),count(distinct family),count(distinct grid_cm),count(distinct shape_sha256)','1',(364,107,364,364)),
            ('patrol','count(*),sum(signed),sum(steps),sum(panels),sum(exposures),sum(frames),sum(fallback)','1',(152,3382,5058,286,856784,29646,78)),
            ('changes','count(*),sum(same_trace),sum(same_messages_sha),sum(same_images_sha),sum(old_strict500),sum(strict500)',"test in ('突现','原段')",(32,32,32,32,7,16)),
            ('returns','min(once_resume_vs_end_ms),max(once_resume_vs_end_ms),sum(identical_ticks),sum(fold_idle_ms=8000)',"test='新图'",(-304,-210,10952,16)),
            ('returns','min(once_resume_vs_end_ms),max(once_resume_vs_end_ms),sum(identical_ticks),sum(fold_idle_ms=8000)',"test='净空'",(96,303,5476,8)),
            ('parking','count(*),sum(split_signed),sum(split_passed),sum(long_passed),sum(base_passed),sum(split_peak_deg>long_peak_deg),sum(blocked),sum(review)','1',(96,3243,96,95,92,43,0,0)),
            ('stations','count(*),sum(alarm_signed),sum(normal_blocked),sum(accepted)',"batch LIKE 'base%'",(52,6,0,44)),
            ('stations','count(*),sum(alarm_signed),sum(normal_blocked),sum(accepted)',"batch LIKE 'guard%'",(44,2,4,28)),
            ('gyro','count(*),sum(gyro_ns>cut_ns)','1',(8,0)),
            ('relay','count(*),sum(complete),sum(passed),sum(entered),sum(strict500),sum(graph8)',"kind!='avoid_clear'",(16,10,10,13,16,0)),
            ('short','sum(passed),sum(strict500),sum(graph8)',"kind!='avoid_clear'",(15,16,0)),
            ('abrupt','sum(complete),sum(passed),sum(body_overlap_ms>0)','1',(8,0,8)),
            ('new','count(*),sum(complete),sum(passed),sum(zero_overlap)',"kind!='avoid_clear'",(32,12,0,32)),
            ('delay','count(*),sum(complete),sum(passed),sum(strict500),sum(alert8)',"batch LIKE 'once%'",(8,6,6,8,6)),
            ('patrol','count(*),sum(local_span_ms=8000),sum(passed)',"reason='hold_timeout'",(24,24,0))]:
            got=cx.execute('SELECT '+fields+' FROM earlystop_'+table+' WHERE '+where).fetchone()
            assert got==expected,(table,fields,got,expected)
        assert cx.execute('SELECT count(*) FROM earlystop_patrol WHERE end_ms>(frames-1)*100').fetchone()==(127,)
        assert cx.execute('SELECT count(*) FROM earlystop_gyro WHERE gyro_full_abs_deg>sr9_full_abs_deg').fetchone()==(2,)
        assert cx.execute('SELECT count(*) FROM earlystop_new a JOIN earlystop_new b USING(site,kind,trace) '
                "WHERE a.mode='direct' AND b.mode='forecast' AND replace(a.batch,'direct','forecast')=b.batch").fetchone()==(16,)
        alarms=cx.execute("SELECT source,graph_hold_ms,wide_ms FROM earlystop_patrol WHERE cohort IN ('new','delay') AND kind!='avoid_clear'").fetchall()
        assert len(alarms)==48
        for source,t,wide in alarms:
            e=next(e for e in load((a/source).with_name('review.json'))['events'] if e['ms']==t)
            assert e['status']=='HOLD' and e['signal']['person'] and not e['signal']['occupied'] and 80<=wide-t<=180
        assert len((a/'route-check.log').read_text().splitlines())==3
        for k,info in load(a/'复盘回读.json')['pages'].items():
            assert sha(Path(info['path']))==info['sha256']
        found=set()
        for root,folder,h in cx.execute("""SELECT 'main',source,trace FROM earlystop_patrol
            UNION ALL SELECT 'split',source,split_trace FROM earlystop_parking
            UNION ALL SELECT 'even','coast/三维/even/'||source,trace FROM earlystop_initial WHERE mode='even'"""):
            p=(a if root=='main' else a.parent)/folder
            assert p.resolve()==p and p.is_relative_to(a.parent) and sha(p)==h
            res=load(p.parent.parent/'result.json')
            assert (res['npz'],res['surface'],res['meta']['angle'],res['meta']['strip'])==(h,'DW',-2.25,True)
            found.add(p)
        assert len(found)==252
        for name,reason,screen in [('U808','complete',1),('U801','complete',1),('early_forecast','complete',1),
                ('guard_falsegreen','panel_unreadable',0),('guard_stuck','complete',0),
                ('return_early_direct','hold_timeout',0),('once_early_forecast','complete',1)]:
            item=json.loads((a/(name+'复跑.log')).read_text().splitlines()[-1])
            assert item['reproduced'] and not item['device'] and not item['authorized']
            assert item['reason']==reason and item['screen']==screen
            tab,col=('parking','split_trace') if name.startswith('U') else ('patrol','trace')
            assert cx.execute('SELECT count(*) FROM earlystop_'+tab+' WHERE '+col+'=? AND site=?',
               (item['trace'],item['site'])).fetchone()[0]>=1
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==51 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==122154+rec['new_paths'] and rec['restored_trees']==38 and rec['rebuilt_pages']==20
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(51,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/面板复核.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3146,old=3146,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['earlystop_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
