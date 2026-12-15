"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_reentry'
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
    assert len(cases)==227 and sum(list(cases.values())[:222])==3084
    for group in ['brake','vision','support','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_reentry/'+group]>0
    return cases


def local():
    from s2r_reentry import grade,fleet
    assert (a/'check.log').read_text().rstrip().endswith('MATCH check')
    verify=(a/'地图回读.log').read_text()
    assert verify.rstrip().endswith('MATCH maps') and verify.count('cases: 136, drift: true')==3
    assert sha(a.parent/'view/正式/巡检地图.html') in verify
    log=(a/'browser.log').read_text()
    for width in (320,390,768,1024,1440):
        assert str(width)+' { n: 24, active: 12, moving: 8 }' in log
    for group in ('brake','support','vision','view'):
        assert ('MATCH '+group) in (a.parent/group/'verify.log').read_text()
    for group,table in grade.TABLE.items():
        file=a/'核验'/(table+'.csv')
        rec=load(file.with_suffix('.json'))
        rows=read(file)
        assert rec['group']==grade.NAMES[group] and not rec['device']
        assert rec['missions']==len(rows) and rec['exposures']==sum(int(r['exposures']) for r in rows)
        assert rec['report']==sha(file) and rec['receipt']==sha(a/group/'回执.json')
        assert rec['design']==sha(a/group/'设计.json')
    assert fleet.fleet()==load(a/'标准组.json')
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        for table,fields,where,expected in [
            ('worlds','count(*),count(distinct grid_cm),count(distinct family),count(distinct shape_sha256)','1',(360,360,107,360)),
            ('worlds','count(*),count(distinct family)',"site like 'U8%' or site like 'V9%'",(40,8)),
            ('patrol','count(*),sum(complete),sum(passed),sum(exposures),sum(signed),sum(panels),sum(provider="gpt"),sum(fallback)',
                    "device=0 and offline=1 and deployment='REVIEW'",(136,112,65,1011892,4004,366,44,92)),
            ('pairs','count(*),sum(old_complete),sum(complete),sum(old_passed),sum(passed),sum(old_overlap>0),sum(body_overlap_ms>0),sum(strict500),sum(entered)',
                    "cohort='runs'",(24,22,18,10,14,8,0,20,8)),
            ('pairs','count(*),sum(old_complete),sum(complete),sum(old_passed),sum(passed),sum(old_overlap>0),sum(body_overlap_ms>0),sum(strict500),sum(entered)',
                    "cohort='held'",(16,16,10,5,5,8,0,7,13)),
            ('held','sum(complete),sum(passed)',"kind='avoid_clear'",(8,8)),
            ('abrupt','count(*),sum(complete),sum(entered),sum(body_overlap_ms>0),sum(passed)','1',(8,8,8,8,0)),
            ('short','count(*),sum(complete),sum(passed),sum(body_overlap_ms>0),sum(strict500)',"batch!='empty'",(24,19,16,0,20)),
            ('brakes','count(*),sum(complete),sum(passed),sum(entered),sum(strict500),sum(panels),sum(signed)',"mode='long'",(96,95,95,0,64,288,3235)),
            ('braking','count(*),sum(old_passed),sum(passed),sum(pass_delta>0),sum(pass_delta<0),sum(peak_delta_deg>0)','1',(96,92,95,4,1,25)),
            ('vision','count(*)','1',(224,)),('support','count(*)','1',(448,)),('phases','count(*)','1',(112,))]:
            got=cx.execute('SELECT '+fields+' FROM reentry_'+table+' WHERE '+where).fetchone()
            assert got==expected,(table,fields,got,expected)
        for folder,h in cx.execute("SELECT path,trace FROM reentry_patrol UNION ALL SELECT path,trace FROM reentry_brakes WHERE mode='long'"):
            rel=Path(folder).relative_to('视觉/转向再入01')
            p=(a.parent if rel.parts[0]=='brake' else a)/rel
            assert p.resolve()==p and p.is_relative_to(a.parent) and sha(p)==h
            res=load(p.parent.parent/'result.json')
            assert (res['npz'],res['surface'],res['meta']['angle'],res['meta']['strip'])==(h,'DW',-2.25,True)
        for name,reason,screen in [('标准回退','drift_rotation',0),('标准修复','complete',1),
                ('成功','complete',1),('超时','action_timeout',0),('留出','complete',0)]:
            item=json.loads((a/(name+'复跑.log')).read_text().splitlines()[-1])
            assert item['reproduced'] and not item['device'] and not item['authorized']
            assert item['reason']==reason and item['screen']==screen
            view='brakes' if name.startswith('标准') else 'patrol'
            assert cx.execute('SELECT count(*) FROM reentry_'+view+' WHERE trace=? AND site=? AND reason=? AND passed=?',
               (item['trace'],item['site'],reason,screen)).fetchone()[0]>=1
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==50 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==115929+rec['new_paths'] and rec['restored_trees']==37 and rec['rebuilt_pages']==19
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(50,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/转向复盘.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3084,old=3084,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['reentry_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
