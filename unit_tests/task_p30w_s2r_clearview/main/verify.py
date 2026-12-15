"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_clearview'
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
    assert len(cases)==222 and sum(list(cases.values())[:214])==3014
    for group in ['load','rate','camera','depth','low','atlas','view']:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_clearview/'+group]>0
    return cases


def local():
    assert (a/'check.log').read_text().rstrip().endswith('MATCH check')
    log=(a/'browser.log').read_text()
    for width in (320,390,768,1024,1440):
        assert str(width)+' { n: 96, before: 59, after: 92, changed: 35 }' in log
    for group in ('atlas','low','depth','rate','camera','load'):
        assert ('MATCH '+group) in (a.parent/group/'verify.log').read_text()
    assert sum(load(a/p/'复算.json')['images'] for p in ('平面投影','深度联动','低障联动','跟踪联动'))==253452
    token=load(a/'核验/核验.json')
    assert token['device']==False and all(sha(a/'核验'/k)==v for k,v in token['hashes'].items())
    with db(a/'巡检.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        std="name='medium' AND batch='standard'"
        for table,fields,where,expected in [
            ('pair','count(*),sum(complete),sum(passed),sum(denied)','device=0 and offline=1',(160,134,117,12)),
            ('pair','sum(previous_complete),sum(complete),sum(previous_pass),sum(passed),sum(passed>previous_pass),sum(passed<previous_pass),sum(panels)',std,(93,92,59,92,34,1,286)),
            ('pair','sum(entered),sum(strict500),min(body_fixed_ms),min(upstream_fixed_ms),sum(previous_overlap>0)',std+" and kind!='avoid_clear'",(0,64,1940,1399,16)),
            ('pair','sum(previous_pass),sum(passed),sum(entered)',"name='medium' and batch!='standard'",(15,18,12)),
            ('maps','count(*),sum(nominal=3)','status="REVIEW" and device=0',(32,29)),
            ('restart','count(*),sum(complete),sum(strict500),sum(passed),sum(entered),sum(body_overlap_ms>0),min(body_fixed_ms)',"batch like 'new%'",(24,21,12,10,16,8,-576.5)),
            ('restart','count(*),sum(complete),sum(passed),sum(body_overlap_ms>0)',"batch like 'old%'",(24,18,8,8)),
            ('photos','count(*),sum(correct),sum(ack)','1',(556,556,556)),
            ('agent','count(*),sum(fallback),sum(ack),sum(provider="gpt")','device=0 and offline=1',(208,144,6148,60)),
            ('render','count(*),sum(passed),sum(exposures)','1',(30,16,187386)),
            ('render','count(*),sum(passed),sum(uncertain)','detector="follow20"',(6,6,0)),
            ('low','count(*),sum(miss),sum(reverse_miss),sum(valid500)','detector="follow20" and target="short"',(128,0,0,64)),
            ('power','count(*),sum(steps),sum(passed)','1',(54,2239920,0)),
            ('comparison','count(*)','1',(32,)),
            ('history','count(*),count(distinct grid_cm),count(distinct family),count(distinct shape_sha256)','1',(352,352,107,352)),
            ('uniform','count(*),sum(complete),count(distinct trace),count(distinct case when complete then family end)','1',(92,88,92,54))]:
            got=cx.execute('SELECT '+fields+' FROM clearview_'+table+' WHERE '+where).fetchone()
            assert got==expected,(table,fields,got,expected)
        for table in ('runs','phase','flat','slope','short','track','pilot','photos'):
            k='digest' if table=='photos' else 'trace'
            for source,h in cx.execute('SELECT source,'+k+' FROM clearview_'+table):
                p=a/source
                assert p.resolve()==p and p.is_relative_to(a) and sha(p)==h
                if table!='photos':
                    plant=load(p.parent.parent/'result.json')
                    assert (plant['npz'],plant['surface'],plant['meta']['angle'],plant['meta']['strip'])==(h,'DW',-2.25,True)
        for site,log in [('U801','U801'),('U812','U812'),('U826','U826-retry')]:
            item=json.loads((a/(log+'.log')).read_text().splitlines()[-1])
            assert item['reproduced'] and not item['device'] and not item['authorized'] and item['screen']==1
            assert cx.execute('SELECT trace FROM clearview_pair WHERE '+std+' AND site=? AND kind=?',(site,item['case'])).fetchall()==[(item['trace'],)]
        for name,reason in [('U814','drift_rotation'),('outage','side_lost')]:
            item=json.loads((a/(name+'.log')).read_text().splitlines()[-1])
            assert item['reproduced'] and item['reason']==reason and not item['screen'] and not item['device']
            assert cx.execute('SELECT count(*) FROM clearview_pair WHERE batch="standard" AND site=? AND kind=? AND name=? AND trace=? AND reason=?',
               (item['site'],item['case'],item['sensor'],item['trace'],reason)).fetchone()==(1,)
        from s2r_clearview.refusal import failures
        assert load(a/'四项复核.json')==failures()
    return True

def report():
    local();tests=suites()
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==49 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==109304+rec['new_paths'] and rec['restored_trees']==36 and rec['rebuilt_pages']==18
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(49,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert load(a/'复盘回读.json')['html']==sha(a.parent/'view/正式/巡检对照.html')
    assert rec['version']==load(a/'复盘回读.json')['version']
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3014,old=3014,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['clearview_20261212'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
