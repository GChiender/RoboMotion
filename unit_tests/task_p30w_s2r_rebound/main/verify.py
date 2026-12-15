"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_rebound.checkpoint import HERE as a,OLD as PARENT,PIN,sha
from s2r_rebound.view import render
from s2r_sameworld.audit import load
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1391,74)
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
    return dict(parent_previous=old["tests"],tests=sum(rows.values()),groups=len(rows),new=sum(n for k,n in rows.items() if k.startswith(a.parent.name+'/')))

from s2r_rebound import checkpoint as source,catalog,branch,patrol
import numpy as np
def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    units=suites()
    assert (units['groups'],units['tests'],units['new'])==(78,1532,141)
    for group in catalog.SCOPES:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            key,name=line.split('  ',1)
            assert sha(Path(name))==key,name
    assert branch.signature()==load(a/'试验.json') and patrol.stamp()==load(a/'航向/计划.json')
    assert (a/'复算.log').read_text().splitlines()[-1]=='三组表格和实测对齐轨迹复算一致'
    assert (a/'全复跑.log').read_text().strip()=='完整重跑一致 60 189410 240'
    assert (a/'浏览.log').read_text().splitlines()==['1280 240 120 912 ok','390 240 120 912 ok']
    r=load(a/'回读.json')
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==r
    assert r['restored_trees']==69 and r['rebuilt_pages']==53 and r['files']==r['restored_paths']==239530
    assert r['new_paths']==721 and not r['remote_uploaded'] and r['previous_sqlite_sha256']==sha(PARENT/'巡检.sqlite3')
    assert r['sqlite_sha256']==sha(a/'巡检.sqlite3') and r['view_sha256']==sha(a/'制动复核.html')
    assert render(a)==(a/'制动复核.html').read_text()
    index=load(a/'备份目录.json')
    assert sha(a/'备份目录.sqlite3')==index['sha256'] and index['batches']==82 and not index['remote_uploaded']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM batches WHERE id=?',(r['version'],)).fetchone()[0]==1
    with database(a/'巡检.sqlite3') as db:
        scalar=lambda s:db.execute(s).fetchone()[0]
        assert scalar('pragma integrity_check')=='ok'
        assert scalar('select count(*) from files')==r['files']
        assert scalar('select sum(rows) from sources')==r['csv_rows']
        for tag,n in dict(jobs=120,record=120,axes=1920,receipts=1792,track=63281,history=240,validation=48,
            rmse=1488,paired=240,states=28800,wheels=960,joints=3840,real=12,tape=84,fault=90,async_count=3600).items():
            assert scalar('SELECT count(*) FROM rebound_'+tag.removesuffix('_count'))==n,tag
        assert scalar('SELECT count(distinct family) FROM rebound_jobs')==30
        assert scalar('SELECT sum(verified) FROM rebound_jobs')==120
        assert scalar('SELECT sum(contact) FROM rebound_jobs')==0
        for path,h in db.execute("SELECT path,sha256 FROM files WHERE groupset='rebound'"):
            base,sub=path.split('制动复核01/',1)
            if sub=='SHA256SUMS':assert h==r['manifest_sha256']
            else:
                root=a.parent if sub.split('/')[0] in catalog.SCOPES else a
                assert sha(root/sub)==h,path
    for x in load(a/'自动/派单结果.json'):
        assert x['site']=='P114' and x['same'] and (x['missing']==[])==(x['arm']!='lost')
        root=Path(x['arm'])/('P114_'+dict(light='jitter',plus='drift',minus='drift',lost='blind')[x['arm']])
        for name in ('log.json','sign.npz','trace.npz'):
            assert sha(a/'自动'/root/name)==sha(a/'航向'/root/name)
    assert len(load(a/'自动/派单结果.json'))==4
    read=source.read
    checks=read(a/'评估/工单.csv')
    arms={k:[x for x in checks if x['arm']==k] for k in ('light','plus','minus','lost')}
    assert all(len(v)==30 and all(x['verified']=='1' for x in v) for v in arms.values())
    assert all(x['outcome']==('no_anchor' if x['arm']=='lost' else 'complete') for x in checks)
    assert all(x['request']=='' for x in arms['light'])
    assert all(int(x['resume'])>int(x['request']) for k in ('plus','minus') for x in arms[k])
    assert all(int(x['resume'])==-1 for x in arms['lost'])
    rows=read(a/'制动/配对.csv')
    assert all(x['stopped']==x['still']=='1' and float(x['momentum_max'])<.001 for x in rows)
    assert [sum(int(x['surge']) for x in rows if x['arm']==arm) for arm in branch.ARMS]==[19,18,8,9]
    assert [x['site'] for x in rows if x['no_load']=='1' and x['arm']=='original']==['P101']
    case={x['arm']:x for x in rows if x['site']=='P101' and x['mode']=='drift'}
    assert len(case)==4 and case['original']['peak_ms']=='80'
    tape=read(a.parent/'real/正式/对照.csv')
    forecasts=read(a/'整段/实测对照.csv')
    raw=read(a.parent/'real/正式/原包核对.csv')
    assert len(raw)==48 and sum(int(x['count']) for x in raw)==3856
    for x in forecasts:
        if x['arm']=='factory':
            y,=[r for r in tape if r['arm']=='sr9' and r['clip']==x['clip']]
            for col in ('leg','wheel','gyro','forecast_deg'):
                assert float(x[col])==float(y['sim_yaw_deg' if col=='forecast_deg' else col])
    axis=read(a/'整段/分轴.csv')
    values={}
    with np.load(a/'整段/实测轨迹.npz',allow_pickle=False) as store:
        for signal in ('leg','wheel','gyro','target'):
            series=[x for x in axis if x['arm']=='factory' and x['signal']==signal]
            bad=max(series,key=lambda x:float(x['rmse']))
            group=[x['axis'] for x in series if x['clip']==bad['clip']]
            idx=group.index(bad['axis'])+1
            trace=store['factory_'+bad['clip']+'_'+signal]
            delta=trace[:,idx+len(group)]-trace[:,idx]
            rms=float(np.sqrt(np.mean(delta**2)))
            assert abs(rms-float(bad['rmse']))<1e-12
            values[signal]=dict(clip=bad['clip'],axis=bad['axis'],rmse=rms,initial=float(delta[0]),
              mean=float(delta.mean()),std=float(np.std(delta)),bias_power=float(delta.mean()**2/rms**2))
    cam,=[x for x in read(a.parent/'pair/正式/前推汇总.csv') if (x['session'],x['n'],x['separate'])==('D','10','0')]
    assert [cam[k] for k in ('usable','latest_over','aligned_over','forward_over')]==['296','296','0','3']
    cpu,=[x for x in read(a.parent/'clock/正式/工单统计.csv') if x['method']=='owner' and x['lag']=='50']
    assert int(cpu['grant_matches'])==118 and int(cpu['matched'])==150
    return dict(units=units,missions=len(checks),classes=30,complete=90,stopped=30,physical_branches=240,real_replays=48,
      archive=dict(files=r['files'],csv_rows=r['csv_rows'],version=r['version'],batches=index['batches'],remote=False),
      controls=sum(int(x['ticks']) for x in checks),visits=sum(int(x['visits']) for x in checks),
      frames=3*len(read(a/'评估/读牌.csv')),longest_exposure_ms=max(int(x['lookback_ms']) for x in checks),
      joint_worst=values,live_agent=False,hardware=False,independent_real_sessions=0)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    result=verify()
    output=a/'summary.json'
    if output.exists():assert result==load(output)
    else:source.put(output,result)
    print(json.dumps(result,ensure_ascii=False))
