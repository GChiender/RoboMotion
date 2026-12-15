"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_rate.clock import HERE as a,PREVIOUS,PIN,PLAN
from s2r_rate.view import render
from s2r_linkbudget.order import read,sha
from s2r_linkbudget.budget import WARM,CALL,TTL,MS
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','latest']:
        lines=(a/(source+'.log')).read_text().splitlines()
        assert len(lines)%4==0 and lines
        for i in range(0,len(lines),4):
            name,d=lines[i].split()
            path=Path(d)
            report=load(path/'run.json')
            raw=(path/'stderr.log').read_text().splitlines()
            assert name not in rows and raw[-1]=='OK' and report['returncode']==0 and report['phase']=='regression'
            assert raw[-3].split()[1]==lines[i+1].split()[1] and not any('skipped' in x.lower() and ' ... skipped ' in x for x in raw)
            rows[name]=int(raw[-3].split()[1])
    assert set(rows)==set((a/'suites.txt').read_text().splitlines())
    new=sum(n for s,n in rows.items() if s.startswith(a.parent.name+'/'))
    assert (sum(rows.values())-new,new,len(rows))==(4511,78,335)
    return sum(rows.values()),new,len(rows)

def verify(bootstrap=False):
    tests,added,count=suites()
    assert sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    for group in ('ray','spin','gpu','load'):
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,file=line.split('  ',1)
            assert sha(Path(file))==digest,file
        assert 'MATCH' in (a/('核对-'+group+'.log')).read_text()
    assert 'Ran 2 tests' in (a/'核对-ray.log').read_text() and (a/'核对-ray.log').read_text().count('OK')==2
    assert (a/'页面.log').read_text().startswith('PASS 96 routes')
    assert render(a)==(a/'巡检节奏.html').read_text()
    actual=load(a/'派单实跑.json')
    assert actual==dict(load(a/'调度/连续.json'),fresh=True) and actual['pending']==['V703'] and not actual.get('error')
    assert [(r['site'],r['approved'],r['pending_capture']) for r in actual['results']]==[('V702',3,0),('V720',2,1)]
    for tag,row in zip(('代入','正式'),actual['results'],strict=True):
        f,=(a/'连续派单'/tag).rglob('trace.npz')
        assert sha(f)==row['trace']
    assert not any((a/'连续派单').rglob('V703'))
    for s in ['V702','V703']:
        orig,=(a/'试验/pauseC/4/ok'/s).rglob('trace.npz')
        final,=(a/'正式/试验/pauseC/4/ok'/s).rglob('trace.npz')
        assert sha(orig)==sha(final)
    evidence={}
    volumes=[]
    for tab,base,n,panels,pending in [('三十','正式',5,21,2),('十五','半速',31,95,1),('候选','代入',32,96,0)]:
        scores=read(a/tab/'执行.csv');visits=read(a/tab/'到站.csv');zones=read(a/tab/'横穿.csv')
        assert len(scores)==len(zones)==32 and len(visits)==panels and sum(int(x['pending_capture']) for x in scores)==pending
        assert sum(int(x['qualified']) for x in scores)==n and all(x['qualified']==x['complete'] for x in scores)
        assert all(x['within']=='1' and abs(float(x['error_deg']))<=5 and float(x['error_mm'])<=80 for x in visits)
        assert all(float(z['body_overlap_raw_ms'])==0 and float(z['gap_mm'])>0 for z in zones)
        assert Counter(x['mode'] for x in scores)==dict(hybrid=16,gpt=16)
        assert len({x['shape_sha256'] for x in scores})==32
        evidence[tab]={}
        for r in scores:
            site=r['site']
            evidence[tab][site]=r
            root=a/base/'试验/pauseC/4/ok'/site
            f,=root.rglob('trace.npz')
            assert sha(f)==r['trace'] and f.relative_to(root).as_posix()==r['source']
            assert sha(next(root.rglob('*-rgb.npz')))==r['rgb_sha']
            assert sha(root/'单穿/camera.npz')==r['clock_sha'] and sha(root/'单穿/unified.npz')==r['monitor']
            assert float(r['max_age_ms'])<=230 and r['reason']==('complete' if r['qualified']=='1' else 'camera_stuck')
            assert load(root/'单穿/设计.json')['device'] is False
            volumes.append(int(r['checked']))
    summary=read(a/'调度/摘要.csv')
    assert len(summary)==33 and Counter(r['state'] for r in summary)=={'COMPLETED':6,'REVIEW':27}
    assert load(a/'正常.json')==load(a/'调度/v10.json') and load(a/'队列示例.json')==load(a/'调度/连续.json')
    for j in summary:
        p=a/'调度'/(j['name']+'.json')
        assert sha(p)==j['digest']
        q=load(p)
        assert q['state']==j['state'] and not any(q[k] for k in ('live_provider','fresh','device','authorized','transit','shared_world'))
        assert q['planned']==[r['site'] for r in q['results']]+q['pending']
        assert all(r['qualified'] for r in q['results'][:-1])
        assert (q['state']=='COMPLETED')==bool(q['results'][-1]['qualified'])
        for r in q['results']:
            assert q['orders'][r['site']]==r['timing']
            if r['timing']!='native':
                raw=evidence[dict(v10='候选',half='十五',high='三十')[r['timing']]][r['site']]
                assert raw['trace']==r['trace'] and r['approved']==int(raw['visits'])
    assert sum(volumes)==524630
    with database(a/'巡检.sqlite3') as db:
        for sql,expected in [
            ('select count(*),sum(ok30),sum(ok15),sum(ok_v10),sum(checked),sum(visits) from rate_map',(32,5,31,32,212091,96)),
            ('select count(*),sum(supported) from rate_camera',(789,782)),
            ('select count(*),sum(warm=0),sum(warm=0 and arm like "%B%" and service_ns<=50000000) from rate_gpu',(2336,2304,16)),
            ('select count(*),sum(moving),sum(three_same),sum(side=2) from rate_repeat',(27,0,27,24)),
            ('select count(*),sum(missed=0) from rate_jitter where lanes=2 and arm="slower"',(576,296)),
            ('select count(*),count(distinct shape),count(distinct grid_cm),count(distinct family) from gap_layouts',(532,532,532,123)),
            ('select count(*) from rate_axes',(4992,)),('select count(*) from rate_mass',(312,)),
            ('select count(*) from files',(215631,))]:
            assert db.execute(sql).fetchone()==expected,sql
    if bootstrap:
        print('MATCH',tests,added,count,len(volumes),sum(volumes))
        return
    assert (a/'复算.log').read_text().strip().endswith('MATCH 96 episodes, 33 queues, 279 conditions, 3456 offsets')
    rec=load(a/'回读.json')
    assert rec==json.loads((a/'恢复核验.log').read_text().splitlines()[-1])
    assert rec['files']==rec['restored_paths']==215631 and rec['restored_trees']==59 and not rec['remote_uploaded']
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3') and rec['view_sha256']==sha(a/'巡检节奏.html')
    inv=load(a/'备份目录.json')
    assert inv['sha256']==sha(a/'备份目录.sqlite3') and inv['remote_uploaded'] is False
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('select count(*) from batches where id=?',(rec['version'],)).fetchone()==(1,)
        assert db.execute('select count(*) from batches').fetchone()==(inv['batches'],)
    return dict(device='P30W-C0-HW0D3',tests=tests,passed=tests,failed=0,errors=0,skipped=0,new=added,
             suites=count,additional_offset_checks=2,simulation_only=True,layouts=532,labels=123,new_layouts=0,
             environments=32,episodes=len(volumes),pairs=sum(volumes),timing_variants=279,offsets=3456,queues=33,
             complete_queues=6,eligible=28,candidate_stations=96,candidate_timing_verified=False,weights_updated=False,
             hardware_validated=False,independent_sessions=0,live_provider=False,local_files=rec['files'],
             index=rec['sqlite_sha256'],viewer=rec['view_sha256'],batches=inv['batches'],remote_uploaded=False)
if __name__=='__main__':
    if '--pre' in sys.argv:verify(True)
    elif '--build' in sys.argv: print(json.dumps(verify(),ensure_ascii=False,indent=2))
    else:
        assert verify()==load(a/'summary.json')
        print('VERIFIED 4589 + 2 offset checks, 96 runs, 33 queues, 215631 paths')
