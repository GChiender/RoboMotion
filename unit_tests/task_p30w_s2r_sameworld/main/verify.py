"""Local, read-only acceptance of the simulations, signed inputs, reports and restore."""
from pathlib import Path
import json,sqlite3,runpy
from contextlib import closing
from s2r_sameworld.summary import HERE as a,summarize,lock
from s2r_sameworld.view import render,read
from s2r_sameworld.audit import sha,load
from s2r_sameworld.run import PARENT,PIN
from s2r_sameworld.queue import approved,decide,choose

def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert old==(5132,140,357)
    rows={}
    for source in ['prev0','prev1','current']:
        lines=(a/(source+'.log')).read_text().splitlines()
        assert len(lines)%4==0 and lines
        for i in range(0,len(lines),4):
            name,d=lines[i].split()
            path=Path(d);report=load(path/'run.json')
            raw=(path/'stderr.log').read_text().splitlines()
            assert name not in rows and raw[-1]=='OK' and report['returncode']==0 and report['phase']=='regression'
            assert raw[-3].split()[1]==lines[i+1].split()[1] and not any(' ... skipped ' in x for x in raw)
            rows[name]=int(raw[-3].split()[1])
    assert set(rows)==set((a/'suites.txt').read_text().splitlines())
    return dict(parent_previous=old[0],tests=sum(rows.values()),groups=len(rows),new=sum(n for k,n in rows.items() if k.startswith(a.parent.name+'/')))

def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    stats=suites()
    for group in ('dynamics','history','pixels'):
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,k=line.split('  ',1)
            assert sha(Path(k))==h,k
    s=summarize()
    assert s==load(a/'对照摘要.json') and lock(a)==load(a/'排班依据.json')
    assert s['all']['both']==19 and s['pool']['both']==15 and s['all']['confirmed']==192
    rows=approved(a)
    assert {r['site'] for r in rows if decide(r,10)}==set(s['replay_candidates'])
    assert choose(rows,10)['site']==s['auto']=='V726'
    assert len(s['replay_candidates'])==14 and not s['overrun']
    assert 'MATCH all audit tables' in (a/'复算.log').read_text()
    assert (a/'同图接续.html').read_text()==render(a)
    pages=[json.loads(x) for x in (a/'页面.log').read_text().splitlines()]
    assert [r['width'] for r in pages]==[1280,390] and all(r['visited']==36 and not r['errors'] for r in pages)
    optical=load(a.parent/'pixels/正式/汇总.json')
    pose=read(a.parent/'pixels/正式/全轨迹.csv')
    assert len(pose)==36 and sum(int(r['ticks']) for r in pose)==optical['trajectory_ticks']==1479820
    assert sum(int(r['received']) for r in pose)==optical['delivered']==440866 and optical['pending']==52
    assert optical['classified']==optical['pixels']==881836 and optical['boundary_rows']==7035
    assert optical['tape_exhausted']==13 and optical['handoffs']==35 and optical['released']==34
    assert all(max(float(x[k]) for k in ['max_x_m','max_y_m'])<=.00000051 and
        max(float(x[k]) for k in ['max_yaw_rad','max_gyro_rad_s'])<=.0000051 for x in pose)
    inventory=load(a/'备份目录.json')
    restore=load(a/'回读.json')
    assert sha(a/'备份目录.sqlite3')==inventory['sha256'] and inventory['batches']==78 and not inventory['remote_uploaded']
    assert sha(a/'巡检.sqlite3')==restore['sqlite_sha256'] and restore['version']==load(a/'锚点.json')['version']
    assert restore['with_queues']==73 and restore['restored_trees']==65 and restore['rebuilt_pages']==48
    assert restore['files']==229473+restore['new_paths'] and restore['view_sha256']==sha(a/'同图接续.html')
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('pragma integrity_check').fetchone()==('ok',)
        assert db.execute('select count(*),sum(complete),sum(stations),sum(eligible),sum(tape_exhausted) from tour_map').fetchone()==(32,51,192,14,13)
        assert db.execute('select count(*),sum(changed),sum(base_late),sum(early_late) from tour_history').fetchone()==(13456,0,1,0)
        assert db.execute('select count(*) from tour_dynamics').fetchone()==(728,)
        assert db.execute("select count(*),count(distinct family),count(distinct grid_cm) from series_worlds").fetchone()==(532,123,532)
        assert db.execute("select sum(accepted),count(distinct pixels) from tour_evidence where arm='normal'").fetchone()==(192,192)
    return dict(**stats,offline=True,simulation_runs=73,replays=728,worlds=532,types=123,layouts=32,returned=51,both=19,visits=192,
        two_round_pool=14,checked_images=optical['pixels'],ticks=optical['trajectory_ticks'],files=restore['files'],csv_rows=restore['csv_rows'],
        layers=restore['restored_trees'],inventory_batches=inventory['batches'],new_field_sessions=0,remote=False,device=False)
if __name__=='__main__':
    report=verify()
    if (a/'summary.json').exists():assert load(a/'summary.json')==report
    print(json.dumps(report,ensure_ascii=False,indent=2))
