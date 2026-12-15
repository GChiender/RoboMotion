"""Prescribed late drift, and native RGB timing as a strictly additional veto."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from math import hypot,dist
import sys,csv,json
import numpy as np
from s2r_traction.rgb_gate import Gate,MS,STEP
from . import mission as m
from .mission import write,sha,require,gc


def drift(t):return .065*min(1.,max(0.,(t-10000)/3000))


class Replay:
    def __init__(self,rows,faults):
        self.start=rows[0]['ready_ns']
        self.last=max(rows[-1]['ready_ns'],max([t for t,k in faults],default=0))
        self.gate=Gate(rows,'early',faults)

    def tick(self,t):
        return self.gate.tick(self.start+t*MS)


read_packet=m.packet


class Late(m.Sensors):
    def update(self,t,w,*other):
        def instrument(plant):
            x,y,h,g=read_packet(plant)
            return round(x+drift(t),6),y,h,g
        with patch.object(m,'packet',instrument):
            answer=super().update(t,w,*other)
        if t%100==0:self.pending[t+100]=(t,*[round(v,2) for v in self.history[t][1][:2]])
        return answer


def source(folder,kind):
    path=folder/('full.jsonl' if kind=='D' else 'fused2.jsonl')
    with path.open() as f:rows=[json.loads(s) for s in f]
    with (folder/'faults.csv').open(encoding='utf-8-sig') as f:
        faults=[(int(r['at_ns']),r['kind']) for r in csv.DictReader(f)]
    require(len(rows)==(5301 if kind=='D' else 576),'incomplete')
    return rows,faults


def combine(v,extra):
    v['alarm']|=extra['person']
    v['block']|=not extra['admit']
    if extra['invalid']:v['fault']=v['fault'] or 'replay_'+(extra['issues'] or ['latched'])[0]


def dynamic(job):
    folder,scene,model,name,src=job
    args=(folder,scene,'flat',model,name,900000)
    if name=='late':
        with patch.object(m,'Sensors',Late):return m.trial(args)
    replay=Replay(*source(src,name))
    applied=[]
    class Attach(m.Sensors):
        def update(self,t,w,state,goal,trigger):
            if trigger and self.start is None:self.start=t
            return super().update(t,w,state,goal,False)
        def __init__(self,*args):
            super().__init__(*args)
            deliver=self.bus.tick
            def sample(now):
                v=deliver(now)
                if self.start is not None:
                    entry=replay.tick(now-80-self.start)
                    applied.append(dict(ms=now-80,obs=entry))
                    combine(v,entry)
                return v
            self.bus.tick=sample
    with patch.object(m,'Sensors',Attach):r=m.trial(args)
    require(applied,'no handover')
    p=folder/r['name']/'input.json'
    write(p,applied)
    r['extra']=sha(p)
    return r


def cold(job):
    folder,scene,model,name,src=job
    rows,faults=source(src,name)
    replay=Replay(rows,faults)
    key=f'{scene["id"]}_{model}_{name}'
    cam=m.Sensors(scene,'clean',803+int(scene['id'][1:]))
    mtr=m.Safety()
    counts,tasks=gc.plan(scene)
    w,probe=m.setup(scene,'flat',model)
    graph=gc.Dispatch(key.replace('_','-'),':memory:',counts)
    cmd=np.zeros(3)
    q=w.data.qpos;v=w.data.qvel
    _,goal,h,_=tasks[0]
    logs=[];state=[];mits=[];reports=[];targets=[];sent=[];permit=False
    for t in range(-3200,0,20):
        _,hit=probe.step(w,cmd)
        require(not hit,'warm contact')
        if t+20<0:cam.update(t+20,w,mtr,goal,False)
    first=None;stop=None
    deliver=cam.bus.tick
    def combine_tick(now):
        visual=deliver(now)
        combine(visual,obs)
        return visual
    cam.bus.tick=combine_tick
    origin=q[:3].copy()
    ticks=(replay.last-replay.start+STEP-1)//STEP+1
    for i in range(ticks):
        t=i*20
        obs=replay.tick(t)
        before=mtr.fault
        est,gz,vision,clear,ok=cam.update(t,w,mtr,goal,False)
        veto=not obs['admit']
        onset=veto and first is None
        if onset:first=t
        if t%200==0 or onset or (before is None and mtr.fault is not None):
            reply=graph.tick(t,cam.settle.stop,person=vision['alarm'],occupied=not clear,healthy=not mtr.fault,
                       visible=not vision['unknown'],connected=mtr.connected,clearance_confirmed=ok and clear)
            reports.append(dict(ms=t,**reply))
            permit=reply['permit']
        request=gc.approach(est,goal,h,permit and ok and not mtr.fault)
        cmd+=np.clip(np.asarray(request)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
        act,hit=probe.step(w,cmd)
        require(not hit and q[2]>.25 and 2*(q[4]**2+q[5]**2)<1.-np.cos(np.pi/4),'physics')
        state.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
        targets.append(request);sent.append(cmd.copy());mits.append(act)
        logs.append([t,permit,obs['admit'],vision['block'],len(obs['full']),len(obs['alerts']),len(obs['telemetry']),
                     cam.settle.stop,obs['age_ns']])
    graph.close()
    require(replay.gate.i==len(rows) and replay.gate.k==len(faults) and replay.gate.j==len(replay.gate.alarms),'partial')
    p=folder/key
    p.mkdir()
    with (p/'ticks.npz').open('xb') as f:
        np.savez_compressed(f,plant=state,mit=mits,axis=w.actor.driver.walk.names,requested=targets,
          command=sent,observations=logs,origin=origin)
    write(p/'graph.json',reports)
    hit=np.array(logs)
    meta=dict(name=key,source=name,model=model,start=replay.start,ticks=ticks,pairs=len(rows),faults=replay.gate.k,
           first_ms=first,permits=int(hit[:,1].sum()),granted=int(hit[:,2].sum()),nonzero=int(np.any(sent,axis=1).sum()),
           peak_m=float(np.max(np.linalg.norm(np.asarray(state)[:,:2]-origin[:2],axis=1))),
           controls=sha(p/'ticks.npz'),graph=sha(p/'graph.json'))
    print(key,ticks,meta['permits'],meta['nonzero'],flush=True)
    return meta


def run(out,group,src=None):
    catalog={s['id']:s for s in m.unseen()+m.layouts()}
    if group=='late':
        jobs=[(out,catalog[sid],model,'late',None) for sid in ('P39','P43','P45') for model in ('sr9','fit1')]
    else:
        jobs=[(out,catalog[sid],model,group,src) for sid in (['P43'] if group.startswith('cold') else list(catalog))
            for model in ('sr9','fit1')]
        if group.startswith('cold'):jobs=[(*a[:3],group[4:],src) for a in jobs]
    out.mkdir()
    write(out/'design.json',dict(script=sha(Path(__file__)),mission=sha(Path(m.__file__)),
       source=sha(src/('full.jsonl' if group.endswith('D') else 'fused2.jsonl')) if src else None,
       jobs=[(s['id'],k,n) for _,s,k,n,q in jobs]))
    with ProcessPoolExecutor(max_workers=min(5,len(jobs))) as pool:
        results=list(pool.map(cold if group.startswith('cold') else dynamic,jobs))
    write(out/'results.json',results)


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None)
