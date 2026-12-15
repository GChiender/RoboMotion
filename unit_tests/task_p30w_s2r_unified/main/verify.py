"""Audit the 512 recorded runs. Does not touch hardware or send messages."""
from pathlib import Path
import sys,hashlib,json,sqlite3,csv
from contextlib import closing
from collections import Counter
from s2r_unified.run import PRIOR,PARENT,HOME,SITES
from s2r_unified import expand,long_check
from s2r_pairpath.schedule import plan

def sha(p):
    with p.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def load(f):return json.loads(f.read_text())
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))
def read(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_unified'
def suites():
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
    assert list(cases)==(a/'suites.txt').read_text().splitlines()
    assert len(cases)==316 and sum(list(cases.values())[:311])==4211
    for group in ["motion","real","pipe","periodic"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_unified/'+group]>0
    return cases


def local():
    assert __debug__ and HOME==a and sha(PRIOR.parent/'SHA256SUMS')==PARENT
    counts=suites()
    assert sum(counts.values())==4343
    for group in ('motion','real','pipe','periodic'):
        assert ('MATCH '+group) in (a/(group+'-verify.log')).read_text()
    assert 'MATCH 512' in (a/'复算.log').read_text()
    assert 'PASS 448 trials' in (a/'atlas.log').read_text()
    assert 'MATCH queue' in (a/'queue.log').read_text()
    allrows=[]
    for base,csvname,jobs in [(a,'执行',long_check.JOBS),(a/'恢复','等帧',expand.ALL)]:
        rows=read(base/'巡检'/(csvname+'.csv'))
        assert [(r['site'],r['profile']) for r in rows]==jobs
        allrows.extend(rows)
        for r in rows:
            site,k=r['site'],r['profile']
            folder=base/'试验'/k/'4/ok'/site
            assert (base/'日志'/(site+'_'+k+'.log.rc')).read_text().strip()=='0'
            assert sha(folder/r['source'])==r['trace'] and sha(folder/'单穿/unified.npz')==r['monitor']
            if k.startswith('pause'):
                assert sha(folder/'单穿/pause.npz')==r['wait_sha']
                if (site,k) in expand.resume.JOBS:
                    assert sha(a/'等帧/试验'/k/'4/ok'/site/r['source'])==r['trace']
        assert len(read(base/'巡检/到站.csv'))==sum(int(r['visits']) for r in rows)
    index={(r['profile'],r['site']):r for r in allrows}
    stats={}
    for tag in dict.fromkeys(k for k,s in index):
        sub=[index[tag,s] for s in SITES]
        stats[tag]=dict(runs=len(sub),completed=sum(int(r['complete']) for r in sub),
            identified=sum(int(r['identified']) for r in sub),pairs=sum(int(r['pairs']) for r in sub),
            reasons=dict(Counter(r['reason'] for r in sub)))
    assert sum(x['pairs'] for x in stats.values())==574658
    assert stats['pauseC']['completed']==32 and stats['pauseR']['identified']==32
    assert stats['clean']['completed']==28 and stats['both']['identified']==28 and stats['releaseR']['identified']==28
    assert stats['odd']['identified']==0 and stats['seven']['identified']==stats['four']['identified']==32
    assert all(index['native',s]['fault_ms']=='140' and not int(index['native',s]['requests']) for s in SITES)
    assert not any(index['pauseR',s]['motion_allowed_ms'] for s in SITES)
    assert all(int(index['pauseC',s]['visits'])==3 for s in SITES)
    assert not any(int(r['long_before'])+int(r['long_after']) for r in read(a/'巡检/静止复核.csv'))
    sites=plan()[1]
    for f in sorted((a/'调度').glob('*.json')):
        d=load(f)
        assert d['simulation'] and not d['device'] and not d['authorized'] and not d['live_provider'] and 'error' not in d
        assert d['pending']==d['planned'][len(d['results']):]
        for r,s in zip(d['results'],d['planned']):
            assert r['site']==s and r['device'] is False and r['trace']==index[d['profile'],s]['trace']
        if f.stem==d['profile']:
            assert d['planned']==sites and d==load(a/('test-'+f.name))
            assert (d['state']=='COMPLETED')==(d['profile']=='pauseC')
            assert len(d['pending'])=={'pauseC':0,'clean':23}.get(d['profile'],27)
    replay=load(a/'独立重跑.json')
    assert replay['fresh'] and replay['pending']==['V703'] and replay['results'][0]['trace']==index['pauseR','V702']['trace']
    restore=load(a/'回读.json')
    assert sha(a/'巡检.sqlite3')==restore['sqlite_sha256']
    assert restore['unified_page']==sha(a/'巡检地图.html')
    assert restore['restored_trees']==55 and restore['rebuilt_pages']==38 and restore['files']==187044+restore['new_paths']
    with db(a/'巡检.sqlite3') as cx:
        for table,n in [('unified_patrol',448),('unified_restore',64),('unified_visits',252),
            ('unified_wait_stops',96),('unified_clock_links',34),('unified_events',368),('unified_stalls',15909),
            ('unified_miss',40),('unified_axes',16),('unified_align',31),('aisle_worlds',532)]:
            assert cx.execute('SELECT count(*) FROM '+table).fetchone()==(n,),table
        assert cx.execute('PRAGMA quick_check').fetchall()==[('ok',)]
    inventory=load(a/'备份目录.json')
    assert not inventory['remote_uploaded'] and inventory['sha256']==sha(a/'备份目录.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('select count(*) from batches where id=?',(restore['version'],)).fetchone()==(1,)
    return dict(device='P30W-C0-HW0D3',simulation_only=True,tests=4343,automated_suite_count=len(counts),
        new=132,old=4211,passed=4343,failed=0,errors=0,skipped=0,maps=32,episodes=512,formal=stats,
        pairs=574658,offline_completed=28,remote=False,live_llm=False,live_passes=0,
        files=restore['files'],index=restore['sqlite_sha256'],atlas=restore['unified_page'],
        local_batches=inventory['batches'])
if __name__=='__main__':
    data=local()
    if '--local' in sys.argv:
        assert data==load(a/'summary.json')
        print('VERIFIED',data['tests'],data['episodes'],data['files'])
    else:print(json.dumps(data,ensure_ascii=False,indent=2))
