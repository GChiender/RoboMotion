"""Independent camera verification and evidence consolidation. One vote per world."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from tempfile import TemporaryDirectory
import sys,json,time
import numpy as np
from .score import SUITE,HERE,SRC,one,require,sha,load,save_one,output
from . import timing,queue
NAMES=('场景','工单','站点','逐轴','相机','轨迹','交接')
def recovery(rows):
    a=[v for v in rows if v['arm']=='full']
    if not a or len({r['site'] for r in a})!=len(a):raise ValueError('duplicate or empty')
    for v in a:
        if v['complete'] not in (0,1,2) or (v['complete']==2)!=(v['outcome']=='complete') or (v['complete']==2 and v['stations']!=6):
            raise ValueError('inconsistent outcome')
    return dict(worlds=len(a),orders=sum(v['complete'] for v in a),stations=sum(v['stations'] for v in a),
       return_twice=sum(v['complete']==2 for v in a),outcomes=dict(Counter(v['outcome'] for v in a)),
       recovered=[v['site'] for v in a if v['old_complete']==1 and v['complete']==2],
       regressed=[v['site'] for v in a if v['old_complete']==2 and v['complete']!=2],
       pending=[v['site'] for v in a if v['complete']!=2])

def received(short,longer,commit,alarm):
    # The first delivered frame unavailable in the cut arm changes age and serial
    # immediately. Commands and all other observations must still match until expiry.
    start=(int(commit)+19999999)//20000000
    end=alarm//20
    if not (0<=start<end<=min(len(short),len(longer)) and
          np.array_equal(short[:start],longer[:start]) and
          np.array_equal(np.delete(short[:end],[15,16],axis=1),np.delete(longer[:end],[15,16],axis=1)) and
          (short[start:end,15:17]!=longer[start:end,15:17]).all()):
        raise ValueError('inconsistent delivery boundary')

def first_common(short,fresh,alarm):
    with np.load(one(short,'camera.npz')) as x,np.load(one(fresh,'camera.npz')) as y:
        a,b=x['pairs'],y['pairs']
        require(np.array_equal(a,b[:len(a)]),'different camera tape')
        next_commit=b[len(a),4] if len(b)>len(a) else None
    edges={}
    with np.load(one(short,'trace.npz')) as a,np.load(one(fresh,'trace.npz')) as b:
        require(np.array_equal(a['warm'],b['warm']),'V708 start')
        for k in ('plant','requested','mit','observations','command'):
            x,y=a[k],b[k]
            n=min(len(x),len(y))
            delta=np.flatnonzero((x[:n]!=y[:n]).reshape(n,-1).any(axis=1))
            tick=(int(delta[0]) if len(delta) else n)*20
            if k=='observations' and next_commit is not None and alarm is not None and next_commit<alarm*1000000:
                received(x,y,next_commit,alarm)
            else:require(alarm is None or tick>=alarm,'premature divergence '+k)
            edges[k]=tick
    return edges

def assemble(cache,dest):
    rows=[]
    for arm,site in SUITE:
        report=load(cache/(arm+'_'+site+'.json'))
        from .certify import packet
        packet(report,arm,site)
        folder=SRC/arm/'normal'/site
        scene,cam,pose,seam=[report[i][0] for i in (0,4,5,6)]
        require((scene['arm'],scene['site'])==(arm,site) and scene['trace']==cam['trace_sha']==pose['trace_sha'] and
            scene['ticks']==pose['ticks']==cam['trajectory_ticks'] and
            scene['boundary']==seam['boundary_count'] and scene['axes']==16 and scene['stations']==sum(x['accepted'] for x in report[2]),'wrong table')
        for k,rec,name in [('trace.npz',scene,'trace'),('camera.npz',cam,'clock_sha'),('设计.json',cam,'design_sha'),
            ('review.json',cam,'review_sha'),('rounds.json',cam,'rounds_sha'),('async.npz',cam,'bus_sha'),
            ('boundary.npz',seam,'boundary_sha'),('unified.npz',pose,'receiver_sha')]:
            require(sha(one(folder,k))==rec[name],'changed source '+site+' '+k)
        rows.append(report)
    tables=[[r for group in pack for r in group] for pack in zip(*rows,strict=True)]
    scenes,jobs,photos,axes,cameras,poses,seams=tables
    require(len(scenes)==len(cameras)==len(poses)==len(seams)==35 and len(axes)==16*len(jobs),'incomplete')
    legacy,valid,cut=scenes[:3]
    require(legacy['outcome']=='deferred' and not legacy['dispatch'] and legacy['end_ms']==492600
        and valid['outcome']=='complete' and valid['end_ms']==812600,'legacy')
    summary=recovery(scenes)
    full=[v for v in scenes if v['arm']=='full']
    new=next(v for v in full if v['site']=='V708')
    q=load(HERE/'自动/调度.json')
    require(q['request']==queue.choose(1200000) and q['request']['site']=='V708' and q['summary']==new
          and not q['hardware'] and not q['online'] and q['simulation']
          and q['images']==next(r for r in cameras if r['arm']=='full' and r['site']=='V708')
          and q['jobs']==[r for r in jobs if r['arm']=='full' and r['site']=='V708']
          and sha(one(HERE/'自动','trace.npz'))==new['trace'],'automatic retry not reproducible')
    distinct=len(set(v['family'] for v in full))
    require(distinct==8 and len(set(v['route'] for v in full))==32 and
        sum(v['old_complete']==1 for v in full)==13 and sum(v['old_complete'] for v in full)==51,'scope')
    clock=load(timing.OUT/'来源.json')
    if clock['first_late'] is None or clock['first_late']>900300:
        if new['end_ms']>900300:
            require(cut['outcome']=='image_deadline' and cut['fault_ms'] and cameras[2]['tape_exhausted'],'missing cut')
    same=first_common(SRC/'cut/normal/V708',SRC/'full/normal/V708',cut['fault_ms'])
    require(legacy['route']==new['route']==cut['route'],'site changed')
    def metrics(lst):
        return dict(pairs=sum(x['pairs'] for x in lst),pixels=sum(x['pixels'] for x in lst),
               ticks=sum(x['trajectory_ticks'] for x in lst),delivered=sum(x['delivered'] for x in lst))
    ok=[v for v in jobs if v['arm']=='full' and v['complete']]
    summary.update(families=distinct,offline=True,device=False,api=False,automatic=q['status'],
        main=metrics(cameras[3:]),checked=metrics(cameras),repeat=metrics([q['images']]),
        physical_runs=36,proof_runs=len(scenes),cut_outcome=cut['outcome'],cut_fault_ms=cut['fault_ms'],
        cut_quiet_ms=cut['quiet_ms'],identical_prefix_ms=same,measure=clock,old_complete=51,axes=len(axes),
        jobs=len(jobs),max_mm=max((v['endpoint_mm'] for v in ok),default=None),max_deg=max((abs(v['endpoint_deg']) for v in ok),default=None),
        completed_ms=[min((v['end_ms'] for v in full if v['complete']==2),default=None),max((v['end_ms'] for v in full if v['complete']==2),default=None)],
        latest_forecast_error=max((v['forecast_error_ms'] for v in full if v['complete']==2),default=None))
    dest.mkdir()
    for k,t in zip(NAMES,tables,strict=True):output(dest/(k+'.csv'),t)
    with (dest/'汇总.json').open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False))

def run(cache,dest,workers,reuse):
    todo=list(SUITE)
    if reuse:todo=[(a,s) for a,s in todo if not (cache/(a+'_'+s+'.json')).exists()]
    until=time.monotonic()+3600
    with ProcessPoolExecutor(workers) as pool:
        futures=[]
        while todo:
            for a,s in todo[:]:
                log=SRC/a/'日志'/f'normal_{s}.log.rc'
                if not log.exists():continue
                require(log.read_text().strip()=='0','failed '+str(log))
                todo.remove((a,s))
                futures.append(pool.submit(save_one,cache,a,s))
            for x in futures:
                if x.done():x.result()
            if todo:
                require(time.monotonic()<until,'missing simulations')
                time.sleep(2)
        for x in futures:x.result()
    while not (HERE/'自动/调度.json').exists():
        require(time.monotonic()<until,'missing dispatch')
        time.sleep(2)
    assemble(cache,dest)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='official':run(HERE/'逐场',HERE/'评估',int(sys.argv[2]),True)
    elif mode=='check':
        with TemporaryDirectory() as d:
            p=Path(d)
            run(p/'cache',p/'dest',int(sys.argv[2]),False)
            for f in (p/'dest').iterdir():require(sha(f)==sha(HERE/'评估'/f.name),'changed '+f.name)
            print('MATCH',len(NAMES)+1)
    else:raise ValueError(mode)
