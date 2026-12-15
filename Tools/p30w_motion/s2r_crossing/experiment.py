"""Synthetic sideline in a separate clocked world. Only arrived packets enter the veto."""
import csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from functools import lru_cache
from s2r_watch import phase
from s2r_lookahead import split,clocks,study as baseline
from s2r_lookahead.study import study,load,write,sha,require
from s2r_jointloop import mission
from . import interlock
from .context import HERE

FEED=HERE.parent/'vision/正式/预警.csv'
PIN='e3144c2a885809c055b90cb0542ffd9763f18bf47a0656412250a6d0ba377fdf'
MEDIUM=FEED.with_name('中速.csv')
MORE=FEED.with_name('中速扩展.csv')
def pins():
    require(sha(MEDIUM)=='b73c8584f326ed9e593f2f7a45cc07c35d408a3fde735b20f9670e6279f56515' and
            sha(MORE)=='dd05842a2ac1839f4e830e54c3539a4e3ec6dde834918f913f1ada8ef40b7eb9','medium')
    require(sha(FEED)==PIN,'feed')
    return {f.name:sha(f) for f in (FEED,MEDIUM,MORE,HERE/'复验计划.md',Path(__file__),HERE/'plan.md',Path(interlock.__file__),
                  Path(clocks.__file__),Path(baseline.__file__),Path(mission.__file__))}

@lru_cache(None)
def records():
    require(sha(FEED)==PIN,'RGB')
    groups={}
    for source in (FEED,MEDIUM,MORE):
      with source.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=(r['site'],int(r['side']),r['variant'],r['case'])
            t=int(r['t_ms'])
            q=groups.setdefault(k,{})
            require(int(r['delivery_ms'])==t+80 and r['warning'] in ('0','1') and t not in q,'frames')
            q[t]=(bool(int(r['warning'])),r['quality'])
    return groups

def approach(name):
    return {'medium':1648,'fast':824}.get(name,2060)

def packets(site,c,name):
    # First/last observations outside the 6.35 s clip use a simulated empty heartbeat.
    # Phase is identical for the matched empty arm and both dynamic arms.
    t0=c['start']+c['at']-approach(name)
    if name=='absent':return
    if name not in ('strip','loss'):
        variant='normal' if name in ('single','fast','medium') else name
        case=name if name in ('fast','medium') else 'inbound'
        if c['target']:group=records()[site,c['side'],variant,case]
        elif name=='medium':group={i:(False,'ok') for i in range(-250,6101,50)}
        else:group=records()[site,1,variant,'empty']
        require(set(group)==set(range(-250,6101,50)),'coverage')
    for i in range(-1000,60000):
        k=t0+i*50
        if k < -129:continue
        if name=='loss' and k>=4000:return
        u=i*50
        if name in ('strip','loss'):
            data=(bool(c['target'] and (0<=u<3500 or 4600<=u<6040)),'ok')
        else:data=group.get(u,(False,'ok'))
        yield site,k,k+80,*data

def deliver(stream):
    item=next(stream,None)
    def read(t):
        nonlocal item
        batch=[]
        while item is not None and item[2]<=t:
            batch.append(item)
            item=next(stream,None)
        return batch
    return read

def arm(site,read,events,name):
    lock=interlock.Receiver(site,duplicate=name not in ('single','medium','fast'))
    class Monitor(mission.Safety):
        def sample(self,t,visual,clear,beat):
            ok=lock.step(t,read(t))
            if lock.fault:self.trip('side_'+lock.fault)
            allowed=super().sample(t,visual,clear and ok,beat)
            events.append([t,lock.stamp,ok,lock.fault,bool(clear),bool(allowed)])
            return allowed
    return Monitor

def scenario():
    plans=clocks.matrix()
    cases={'standard':plans['known-native']}
    cases.update({str(t):plans[str(t)+'-wait'] for t in clocks.TIMES})
    cfg=cases['standard']['cfg']
    from s2r_sweep import study as geometry
    for i,(s,m) in enumerate(cfg['maps'].items()):
        if s in split.world.FULL:continue
        cfg['closures'][s]=split.route(cfg,s)
        for slot in ['left','right','clear']:
            key='avoid_'+slot
            c=geometry.setup(dict(m,id='S'+str(601+i)),cfg['closures'][s]['legs'],key,slot,0.)
            require(c['line_offset']==0.,'off axis')
            cfg['conditions'][key][s]=c
            j=[s,key,'lookout']
            cases['standard']['tasks'].append(j)
            if j not in cfg['jobs']:cfg['jobs'].append(j)
    return cases

def schedule(cases,stage):
    jobs=[]
    for batch,d in cases.items():
        for task in d['tasks']:
            s,k,a=task
            if k not in ('avoid_clear','avoid_left','avoid_right'):continue
            standard=batch=='standard'
            names=['strip','normal'] if standard or k!='avoid_clear' else []
            if standard and k=='avoid_right':names+=['camouflage','occluded','step','dim']
            if standard and k=='avoid_clear':names+=['absent','loss']
            if stage=='full':
                if s not in split.world.FULL:names=['medium']
                elif k!='avoid_clear':names+=['medium']+(['single','fast'] if standard else [])
                elif standard:names+=['medium']
            for name in names:
                if stage=='pilot' and (s!='U801' or not (standard or batch=='4451') or
                    k=='avoid_left' or name not in ('absent','loss','normal','strip')):continue
                jobs.append((batch,name,*task))
    require(len(jobs)==len(set(jobs)) and stage in ('pilot','full'),'jobs')
    return sorted(jobs,key=lambda x:(x[1]!='medium',x[3]!='avoid_right',x[0]))

def folder(root,j):
    return root/j[0]/j[1]

def run(args):
    root,model,d,j=args
    batch,name,s,k,a=j
    cfg=d['cfg'];c=cfg['conditions'][k][s]
    target=folder(root,j)
    events=[]
    cls=arm(s,deliver(packets(s,c,name)),events,name)
    with patch.object(mission,'Safety',cls),patch.object(phase,'MS',d['horizon']),patch.object(baseline.restart,'Reconfirm',baseline.adapter()):
        record=study.timed((target,model,cfg,s,k,a))
    require(events and events[0][0]==0,'no observations')
    token=target/k/a/(s+'-link.json')
    write(token,events)
    log=load(next((target/k/a).rglob(s+'_sr9_flat_clean/review.json')))
    print(*j,log['reason'],next((e[:4] for e in events if not e[2]),None),log['restarts'],flush=True)
    return dict(job=j,record=record,link=sha(token))

def launch(root,workers,stage):
    require(1<=workers<=18,'workers')
    cases=scenario()
    jobs=schedule(cases,stage)
    root.mkdir()
    design=dict(inputs=pins(),jobs=jobs,stage=stage,device=False,cases=cases)
    write(root/'设计.json',design)
    model=study.model()
    for j in jobs:
        f=folder(root,j)/j[3]/j[4]/'mask/alert'
        if not f.exists():study.runs.e.previous.sim.tx.prepare(f,cases[j[0]]['cfg']['maps'])
    print('Prepared',len(jobs),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        fs=[pool.submit(run,(root,model,cases[j[0]],j)) for j in jobs]
        for f in as_completed(fs):f.result()
        require(pins()==design['inputs'],'inputs changed')
        write(root/'回执.json',[f.result() for f in fs])

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
