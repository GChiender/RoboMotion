"""Local evidence validation. No networking or device permission."""
from pathlib import Path
import csv,json,sys,sqlite3
from contextlib import closing
from collections import Counter
from s2r_support.plant import HERE as a,sha,PARENT,PIN,audit
from s2r_support import compare,ledger
from s2r_support.mission import read
from s2r_support.view import render
from tempfile import TemporaryDirectory
def load(f):return json.loads(f.read_text())
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    rows={}
    for source in ['reg0','reg1','reg2','reg3','regfinal']:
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
    assert (sum(rows.values())-new,new,len(rows))==(4407,55,326)
    return sum(rows.values()),new,len(rows)

def recorded():
    assert __debug__ and sha(PARENT/'SHA256SUMS')==PIN
    assert audit()==load(a/'冻结.json')['code'] and compare.freeze(a)==load(a/'冻结.json')
    assert load(a/'相位/冻结.json')['result']==dict(joint_us=1450,imu_us=1000,hits=942,n=1003,distance=450)
    assert (a/'check.log').read_text().strip().endswith('MATCH 256')
    assert render(a)==(a/'信号对照.html').read_text()
    for key in ('contact','short','torque','output'):
        for line in (a.parent/key/'SHA256SUMS').read_text().splitlines():
            v,p=line.split('  ',1);assert sha(Path(p))==v
    assert set(p.name for p in (a/'恢复基线').iterdir())=={'巡检.sqlite3','上版.json'}
    for name,clips,cross in [('信号/试验',['C184','D7','D9'],[23,13,20]),('前史/修正信号',['C184'],[22])]:
        rows=read(a/(name+'.csv'))
        assert len(rows)==64*len(clips)
        for clip,count in zip(clips,cross):
            panel={int(r['mask']):r for r in rows if r['clip']==clip}
            assert set(panel)==set(range(64)) and len({r['command'] for r in panel.values()})==1
            assert sum(bool(x['first_s']) for x in panel.values())==count
            assert all(int(r['steps'])==8000 and (float(r['peak_deg'])>15)==bool(r['first_s']) for r in panel.values())
    updates=read(a/'整段/更新.csv')
    assert len(updates)==12516 and all(max(int(r[k]) for k in ['previous','joint','imu'])<
        min(int(r['tick']),int(r['paired'])) and int(r['strict'])==1 for r in updates)
    fixed=[r for r in updates if int(r['joint_us'])==1450]
    c=[r for r in fixed if r['clip']!='D12']
    d=[r for r in fixed if r['clip']=='D12']
    assert (len(c),sum(int(r['hit']) for r in c),len(d),sum(int(r['hit']) for r in d))==(3645,3521,2613,2572)
    assert [int(r['update']) for r in d if r['hit']=='0']==[*range(31),*range(250,255),*range(2552,2557)]
    cases=[json.loads(line) for line in (a/'诊断.jsonl').read_text().splitlines()]
    assert [(r['hits'],r['n']) for r in cases]==[(k,2613) for k in (2572,2603,2582,2613)]
    assert sum(float(r['difference'])>0 for r in read(a/'对比/D轴差.csv'))==14
    note=load(a/'回读.json')
    assert note['files']==209381+note['new_paths'] and note['restored_trees']==57 and not note['remote_uploaded']
    assert sha(a/'巡检.sqlite3')==note['sqlite_sha256'] and sha(a/'信号对照.html')==note['view_sha256']
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==note
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('select count(*),count(distinct shape),count(distinct grid_cm),count(distinct family) from gap_layouts').fetchone()==(532,532,532,123)
        assert db.execute('SELECT count(*),count(distinct axis) FROM spt_response').fetchone()==(4096,16)
        assert db.execute("SELECT count(*) FROM spt_missing WHERE clip='D12'").fetchone()==(41,)
        assert db.execute('SELECT count(*) FROM files').fetchone()==(note['files'],)
    inv=load(a/'备份目录.json')
    assert not inv['remote_uploaded'] and sha(a/'备份目录.sqlite3')==inv['sha256']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('select count(*) from batches where id=?',(note['version'],)).fetchone()==(1,)
    return note,inv

def queues():
    rows=read(a/'复跑/复跑.csv')
    visits=read(a/'复跑/到站.csv')
    assert Counter(r['mode'] for r in rows)=={'hybrid':16,'gpt':16}
    assert len({r['site'] for r in rows})==len({r['shape_sha256'] for r in rows})==len(rows)==32
    assert len(visits)==96 and all(r['within']=='1' for r in visits)
    for r in rows:
        b=a/'巡检/试验/pauseC/4/ok'/r['site']
        f=b/r['source']
        assert r['profile']=='pauseC' and int(r['complete'])==int(r['qualified'])==int(r['restarts'])==1
        assert f.resolve().is_relative_to(b.resolve()) and sha(f)==r['trace']
        assert sha(next(b.rglob('*-rgb.npz')))==r['rgb_sha']
        for key,name in [('clock_sha','camera'),('wait_sha','pause'),('monitor','unified')]:
            assert sha(b/'单穿'/(name+'.npz'))==r[key]
        screens=[v for v in visits if v['site']==r['site']]
        assert [v['station'] for v in screens]==['1','2','3']
        assert all(sha(f.with_name('station'+x['station']+'.png'))==x['photo'] for x in screens)
    assert load(a/'验证派单.json')==load(PARENT/'main/排单.json')
    with TemporaryDirectory() as d:
        assert ledger.build(a,Path(d)/'调度复核.sqlite3')==sha(a/'调度复核.sqlite3')
    return rows,visits
def verify():
    count,new,suite=suites()
    note,inv=recorded()
    rows,visits=queues()
    return dict(device='P30W-C0-HW0D3',simulation_only=True,tests=count,passed=count,failed=0,errors=0,skipped=0,
        suites=suite,new=new,old=count-new,layouts=532,labels=123,tested_maps=32,new_maps=0,visits=len(visits),
        episodes=len(rows),frames=sum(int(r['checked']) for r in rows),generated_pairs=sum(int(r['pairs']) for r in rows),
        mission_seconds=sum(int(r['end_ms']) for r in rows)/1000,review_orders=140,normal_orders=2,
        conditional_branches=256,measured_ticks=2613,matched_ticks=2572,accepted=False,
        files=note['files'],batches=inv['batches'],index=note['sqlite_sha256'],html=note['view_sha256'],
        real_verified=False,live_provider=False,remote_uploaded=False)
if __name__=='__main__':
    if '--pre' in sys.argv:print(suites(),recorded()[0]['files'])
    elif '--build' in sys.argv:print(json.dumps(verify(),indent=2,ensure_ascii=False))
    else:
        result=verify()
        assert result==load(a/'summary.json')
        print('VERIFIED',result['tests'],result['episodes'],result['layouts'],result['files'])
