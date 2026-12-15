"""Verify local trials and campaign receipts on this machine. No real sensor or remote access."""
from pathlib import Path
from contextlib import closing
from collections import Counter
import json,sys,sqlite3
from s2r_linkbudget.trial import HERE as a,PREV,PIN,PLAN
from s2r_linkbudget.view import render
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
    assert (sum(rows.values())-new,new,len(rows))==(4462,49,330)
    return sum(rows.values()),new,len(rows)

def hardware_history():
    for sub in ('source','prefix','speed'):
        for row in (a.parent/sub/'SHA256SUMS').read_text().splitlines():
            h,path=row.split('  ',1)
            assert sha(Path(path))==h
    speed=load(a.parent/'speed/summary.json')
    assert speed['measurements']==4608 and speed['matched_reference']==9216
    assert speed['can_continue_experiment']==[False,False]
    roots=read(a.parent/'prefix/正式/复验.csv')
    selected=[r for r in roots if r['selected']=='1']
    assert selected and all(r['hits']=='2572' and r['n']=='2613' for r in selected)
    z=read(a/'实拍/计时.csv')
    assert len(z)==8 and all(r['at50ms']=='0' and int(r['clean_ns'])==0 for r in z)
    assert min(int(r['minimum_bad']) for r in z)==123
def evidence():
    assert __debug__ and sha(PREV/'SHA256SUMS')==PIN and sha(a/'plan.md')==PLAN
    assert (a/'复算.log').read_text().strip().endswith('MATCH 66 trials, 30 queues, 10 budgets, 8 camera tests')
    assert (a/'页面.log').read_text().startswith('PASS 10 profiles') and render(a)==(a/'巡检时限.html').read_text()
    cases=read(a/'诊断/阶段.csv')
    assert len(cases)==52940
    columns=read(a/'诊断/汇总.csv')
    assert len({r['mode'] for r in columns})==len(columns)==10
    for r in columns:
        mode=r['mode']
        cohort=[q for q in cases if q['mode']==mode]
        assert [int(q['seq']) for q in cohort]==list(range(7,5301))
        prior=WARM
        for q in cohort:
            stamp=int(q['front']);rear=int(q['rear'])
            end=int(q['end']);tick=int(q['tick'])
            assert stamp<rear<=int(q['rx'])<=end and tick%CALL==0 and tick-CALL<end<=tick
            assert prior==int(q['prior']) and prior+TTL-tick==int(q['slack'])
            assert int(q['miss'])==int(tick>prior+TTL)
            if mode=='proposal':
                assert int(q['dq'])==rear+45*MS and int(q['rx'])==rear+65*MS and end==rear+115*MS
            prior=stamp-int(q['margin'])
        assert sum(int(q['miss']) for q in cohort[1:])==int(r['bad'])
        assert int(r['open_tick'])==int(cohort[0]['tick'])
    assert all([int(r['bad']) for r in columns if r['mode']==k]==[n] for k,n in
        [('native',5293),('instant',107),('proposal',0),('prior20',0),('dqHost',39)])
    copied=load(a/'回读.json')
    assert sha(a/'巡检.sqlite3')==copied['sqlite_sha256'] and sha(a/'巡检时限.html')==copied['view_sha256']
    assert copied['files']==209455+copied['new_paths']==211956 and copied['restored_trees']==58 and not copied['remote_uploaded']
    assert json.loads((a/'恢复核验.log').read_text().splitlines()[-1])==copied
    with database(a/'巡检.sqlite3') as db:
        assert db.execute('select count(*),count(distinct shape),count(distinct grid_cm),count(distinct family) from gap_layouts').fetchone()==(532,532,532,123)
        assert db.execute('select count(*),sum(checked),count(distinct family),sum(complete),sum(qualified),sum(active) from bgt_link').fetchone()==(32,141364,8,32,32,32)
        assert db.execute('select count(*),min(worst_slack) from bgt_bound').fetchone()==(5293,5004812)
        assert db.execute('select count(*),sum(within) from bgt_visits').fetchone()==(96,96)
        assert db.execute('select count(*) from files').fetchone()==(copied['files'],)
        assert db.execute("select count(*) from unified_runs where profile='native' and reason='image_deadline' and fault_ms=140 and requests=0").fetchone()==(32,)
    return copied
def physics():
    totals=[]
    for folder,table,n in [('', '巡检/执行',32),('整拍','边界/整拍',2),('迟到','边界/迟到',32)]:
        rows=read(a/(table+'.csv'))
        assert len({r['site'] for r in rows})==len(rows)==n
        for r in rows:
            base=a/folder/'试验/pauseC/4/ok'/r['site']
            trace=base/r['source']
            assert trace.resolve().is_relative_to(base.resolve()) and sha(trace)==r['trace']
            assert sha(base/'单穿/camera.npz')==r['clock_sha'] and sha(base/'单穿/unified.npz')==r['monitor']
            assert sha(next(base.rglob('*-rgb.npz')))==r['rgb_sha']
            assert load(base/'单穿/设计.json')['device'] is False
            if folder=='迟到':
                assert r['terminal']=='image_deadline' and r['fault_ms']=='35260' and r['end_ns']=='35260000001'
            else:assert r['complete']==r['qualified']=='1' and r['visits']=='3'
        totals.extend(rows)
    series=read(a/'调度/摘要.csv')
    assert len(series)==30 and Counter(r['state'] for r in series)=={'REVIEW':29,'COMPLETED':1}
    used=load(a/'调度/正常.json')['planned']
    assert len(used)==len(set(used))==28 and {r['case'] for r in series[2:]}==set(used)
    for row in series:
        case=row['case'];file=a/'调度'/(case+'.json');x=load(file)
        assert sha(file)==row['sha256'] and x['planned']==used
        assert not any(x[k] for k in ['device','authorized','live_provider','shared_world','fresh'])
        count=28 if case=='正常' else (1 if case=='历史' else 1+used.index(case))
        assert [r['site'] for r in x['results']]==used[:count] and x['pending']==used[count:]
        assert row['reason']==x['results'][-1]['terminal']=={'正常':'complete','历史':'image_deadline'}.get(case,'image_deadline')
        assert sum(int(r['approved']) for r in x['results'])==int(row['approved'])==3*(count-int(case!='正常'))
    return totals
def extra():
    x=load(a/'队列示例.json')
    assert x['pending']==['V704'] and x['state']=='REVIEW' and [r['approved'] for r in x['results']]==[3,0]
    assert load(a/'派单实跑.json')==dict(x,fresh=True)
    root=a/'连续派单'
    t=sorted(root.rglob('trace.npz'))
    assert len(t)==3 and not list(root.rglob('V704'))
    for key in x['results']:
        src=root/('迟到' if key['profile']=='late' else '')/'试验/pauseC/4/ok'/key['site']
        assert sha(next(src.rglob('trace.npz')))==key['trace']
    assert sha(next((root/'试验/pauseC/4/ok/V703').rglob('trace.npz')))==next(
        r['trace'] for r in read(a/'巡检/执行.csv') if r['site']=='V703')
def verify(pre):
    tests,new,n=suites()
    hardware_history()
    r=evidence()
    runs=physics()
    if pre:
        print('MATCH',tests,n,r['files'],len(runs))
        return
    extra()
    inv=load(a/'备份目录.json')
    assert not inv['remote_uploaded'] and sha(a/'备份目录.sqlite3')==inv['sha256']
    with database(a/'备份目录.sqlite3') as db:
        assert db.execute('select count(*) from batches where id=?',(r['version'],)).fetchone()==(1,)
        assert db.execute('select count(*) from batches').fetchone()==(inv['batches'],)
    return dict(device='P30W-C0-HW0D3',simulation_only=True,tests=tests,passed=tests,failed=0,errors=0,skipped=0,
        suites=n,new=new,old=tests-new,layouts=532,labels=123,tested_maps=32,new_maps=0,sites_eligible=28,
        nominal_visits=96,episodes=len(runs),frames=sum(int(row['checked']) for row in runs),
        review_orders=29,normal_orders=1,late_review=32,simultaneous_controls=2,historical_starts=0,
        real_pairs=576,repeated_benchmarks=4608,deadline_reached=0,physical_timing_validated=False,
        measured_ticks=2613,matched_ticks=2572,files=r['files'],batches=inv['batches'],index=r['sqlite_sha256'],
        html=r['view_sha256'],real_verified=False,live_provider=False,remote_uploaded=False)
if __name__=='__main__':
    if '--pre' in sys.argv:verify(True)
    elif '--build' in sys.argv:print(json.dumps(verify(False),indent=2,ensure_ascii=False))
    else:
        result=verify(False)
        assert result==load(a/'summary.json')
        print('VERIFIED',result['tests'],result['episodes'],result['layouts'],result['files'])
