"""Double crossing in the archived P30W simulation, with separate range and RGB clocks."""
from pathlib import Path
import json,sys,heapq,math
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from s2r_dispatch import proof
from s2r_async import route
from s2r_frontier import transfer as tx
from s2r_rgb.inputs import jsonl,require,sha,write
from s2r_arrival import long_route as history
from . import delivery

MS=1_000_000
TEST=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recovery/main'
MODES=('instant','queued','alert')
O=history.O
CAM=history.CAM
def design(site):
    n=int(site[1:])-1
    return dict(distance_cm=105+10*(n%4),direction=1 if n%2==0 else -1,
                provider='gpt' if (n//2+n//4)%2 else 'hybrid')

def target(site):
    info=design(site)
    def marker(origin,age):
        if origin is None or not (0<=age<2200 or 3300<=age<5500):return None
        x,y,h=origin
        b=info['direction']*(1 if age<2200 else -1)*((age%3300-1100)*.0008)
        r=info['distance_cm']/100
        return x+r*math.cos(h)-b*math.sin(h),y+r*math.sin(h)+b*math.cos(h)
    return marker

@lru_cache(maxsize=1)
def cost():
    data=route.original(CAM)
    samples=jsonl(CAM/'gpu.jsonl')
    first=[]
    for i,(v,p) in enumerate(zip(data,samples,strict=True)):
        a=v['received_ns']
        require(i==v['seq']==p['seq'] and a==max(p['due']) and p['done']==v['ready_ns'],'clock')
        first.append((p['done']-a,tuple(t-a for t in p['first'])))
    return first

def execute(job):
    dest,model,margin,site,mode=job
    require(mode in MODES,'mode')
    rig=design(site)
    root=dest/mode
    cue=[]
    class Delayed(route.sim.Sensors):
        def update(self,*args):
            v=super().update(*args)
            if v is None:return v
            est,gyro,visual,sensor,ok=v
            # The simulated safety layer samples the same delayed queue inside update.
            require(self.extra.records[-1][0]==args[0],'missing range')
            return est,gyro,visual,self.clear,ok
    class TwoStage(route.Camera):
        def capture(self,t,flags):
            super().capture(t,flags)
            i,_,stamp,end,a,b,copies=self.records[-1]
            if not copies:return
            svc,first=cost()[i+1]
            for at in delivery.tips(end,svc,first,(a,b)):
                require(stamp<=at<=end,'order')
                heapq.heappush(self.c.alerts,(at,i,True))
                cue.append([i,at])
    original=route.mission.simulate
    def provider(entry):
        require(entry[-2:]==('hybrid','normal'),'dispatch')
        return original((*entry[:-2],rig['provider'],'normal'))
    with ExitStack() as stack:
        stack.enter_context(patch.object(route.mission,'simulate',provider))
        stack.enter_context(patch.object(route.sim.sight,'marker',target(site)))
        if mode!='instant':
            stack.enter_context(patch.object(proof,'Range',delivery.Range))
            stack.enter_context(patch.object(route.sim,'Sensors',Delayed))
        if mode=='alert':stack.enter_context(patch.object(route,'Camera',TwoStage))
        item=tx.execute((O,root,model,margin,site,'sr9'))
    result=dict(site=site,mode=mode,rig=rig,cue=cue,item=item)
    write(root/(site+'.json'),result)
    return result

def config():
    route.mission.offline()
    cost()
    maps,model,meta=tx.setup(O)
    require(route.PROFILES['goal']==(30,80),'profile')
    terrain=O/'视觉/接近串联01/screen/冻结.json'
    require(tx.m.load(terrain)==meta,'changed controller')
    return {k:v for k,v in maps.items() if k.startswith('F')},model,meta

def run(dest,part,n):
    maps,model,meta=config()
    require(len(maps)==32 and part in ('pilot','repeat','rest') and 1<=n<=18,'plan')
    sites=sorted(maps)[:4] if part!='rest' else sorted(maps)[4:]
    jobs=[(s,r) for s in sites for r in MODES]
    paths=[TEST/'plan.md',Path(__file__)]+[Path(x.__file__) for x in (route,route.sim,proof,tx,delivery,route.sim.sight)]
    dest.mkdir()
    meta_info=dict(sha={p.name:sha(p) for p in paths},profiles=route.PROFILES['goal'],maps=maps,
            model=meta,source=route.MANIFEST,jobs=jobs,overlay={k:design(k) for k in sites})
    write(dest/'设计.json',meta_info)
    for m in MODES:tx.prepare(dest/m,maps)
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(execute,[(dest,model,meta['margin'],s,r) for s,r in jobs]))
    write(dest/'运行.json',data)
    print('finished',len(data))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
