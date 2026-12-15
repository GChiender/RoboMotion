"""Local evidence validation. No networking or device permission."""
from pathlib import Path
import csv,json,sys,sqlite3
from contextlib import closing
from collections import Counter
from s2r_gapstudy.review import HERE as a, sha, read, TAGS, folder
from s2r_gapstudy.trial import run,PARENT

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
    assert (sum(rows.values())-new,new,len(rows))==(4343,64,321)
    return sum(rows.values()),new,len(rows)

def verify(full):
    assert __debug__ and sha(run.HOME.parent/'SHA256SUMS')==PARENT
    count,new,suite=suites()
    for key in ('real','clock','motion','isolate'):
        for line in (a.parent/key/'SHA256SUMS').read_text().splitlines():
            v,p=line.split('  ',1);assert sha(Path(p))==v
    rows=read(a/'核验/复核.csv')+read(a/'核验/前进.csv')
    by={(r['profile'],r['site']):r for r in rows}
    assert len(by)==len(rows)==128 and {r['site'] for r in rows}==set(run.SITES)
    assert all(sum(1 for r in rows if r['profile']==p)==32 for p in TAGS)
    assert Counter(r['mode'] for r in rows)=={'gpt':64,'hybrid':64}
    assert len({r['trace'] for r in rows})==96 and sum(int(r['active']) for r in rows)==80
    assert all(0<=float(r['reaction_ms'])<20 and int(r['fault_ms'])>0 for r in rows)
    for r in rows:
        b=folder(a,r['site'],r['profile']);f=b/r['source']
        assert f.resolve().is_relative_to(b.resolve()) and sha(f)==r['trace']
        d=load(f.with_name('review.json'))
        assert d['fault']==r['reason'] and not d['checks'] and len(d['restarts'])==int(r['profile']=='drive')
        if full:
            assert sha(next(b.rglob('*-rgb.npz')))==r['rgb'] and sha(b/'单穿/unified.npz')==r['monitor']
            assert sha(b/'单穿/camera.npz')==r['camera']
    for t in TAGS:
        q=load(a/'调度'/(t+'.json'))
        assert q['state']=='REVIEW' and not q['authorized'] and not q['device'] and not q['live_provider']
        assert q['pending']==q['planned'][1:] and len(q['pending'])==27
        assert q['results'][0]['trace']==by[t,'V702']['trace']
    seq=load(a/'排单.json')
    assert seq['pending']==['V704'] and seq['state']=='REVIEW' and not seq['authorized']
    assert [x['approved'] for x in seq['results']]==[3,0]
    assert seq['results'][1]['trace']==by['drive','V703']['trace']
    assert load(a/'整单.json')==dict(seq,fresh=True)
    for info in seq['results']:
        assert sha(next((a/'整单').rglob(info['site']+'/单穿/**/trace.npz')))==info['trace']
    assert load(a/'重算.json')['results'][0]['trace']==by['drive','V702']['trace']
    note=load(a/'回读.json')
    assert note['files']==204945+note['new_paths'] and note['restored_trees']==56 and not note['remote_uploaded']
    assert sha(a/'巡检.sqlite3')==note['sqlite_sha256'] and sha(a/'巡检地图.html')==note['atlas_sha256']
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('select count(*),count(distinct shape),count(distinct grid_cm),count(distinct family) from gap_layouts').fetchone()==(532,532,532,123)
        assert set(t for t, in db.execute('select site from gap_recurrence'))=={'V714','V728','V730'}
        assert db.execute('select count(*) from gap_provenance').fetchone()==(128,)
        assert db.execute('select count(*) from gap_stop').fetchone()==(128,)
        assert db.execute('select count(*) from gap_stop s join aisle_worlds a using(site) where s.shape=a.shape_sha256').fetchone()==(128,)
    inv=load(a/'备份目录.json')
    assert not inv['remote_uploaded'] and sha(a/'备份目录.sqlite3')==inv['sha256']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('select count(*) from batches where id=?',(note['version'],)).fetchone()==(1,)
    return dict(device='P30W-C0-HW0D3',simulation_only=True,tests=count,passed=count,failed=0,errors=0,skipped=0,
        suites=suite,new=new,old=count-new,layouts=532,labels=123,tested_maps=32,episodes=len(rows),traces=96,
        drive_episodes=32,late_movement=3,active_before_fault=80,stopped=128,frames=sum(int(r['checked']) for r in rows),
        files=note['files'],batches=inv['batches'],index=note['sqlite_sha256'],html=note['atlas_sha256'],
        real_verified=False,live_provider=False,remote_uploaded=False)
if __name__=='__main__':
    full='--full' in sys.argv
    result=verify(full)
    if full:
        assert result==load(a/'summary.json')
        print('VERIFIED',result['tests'],result['episodes'],result['layouts'],result['files'])
    else:print(json.dumps(result,indent=2,ensure_ascii=False))
