"""One finite differential correction per clipped stop. Local simulations only."""
from collections import deque
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import math,sys
import numpy as np
from s2r_frontier.age import delayed
from . import after,drift,drift_score,batch as b
from .batch import require,m,csv_out,train
PLAN=train.PLAN.with_name('pulse.md')

def controller():
    class Window(delayed(100,True)):
        def reset(self):
            super().reset()
            self.history=deque(maxlen=6)
            self.origin=None
            self.window=None
            self.actual=np.zeros(4)
        def apply(self,cmd,q,v,mit):
            if self.sample is None:raise ValueError('pose')
            h,goal=self.sample[2],self.sample[4]
            out=super().apply(cmd,q,v,mit)
            if self.stop is None:return out
            if self.origin is None:self.origin=h,goal
            start,target=self.origin
            turn=math.remainder(start-h,math.tau)
            err=math.remainder(target-h,math.tau)
            self.history.append(h)
            if self.window is None and len(self.history)==6:
                speed=math.remainder(self.history[0]-h,math.tau)/.1
                outward=turn*speed>0 and abs(speed)>.05 and err*turn>0
                near=abs(math.remainder(target-start,math.tau))<=math.radians(3)
                angle=abs(turn)>math.radians(3.5) or (abs(turn)>=math.radians(2) and abs(err)>math.radians(3.5))
                if outward and near and angle:self.window=0
            if self.window is None:
                self.actual=out[-4:,2].copy()
                return out
            extra=0.
            if self.window<50 and turn*err>0:
                extra=math.copysign(32.*min(abs(err),abs(turn)),turn)
            self.window+=1
            target_nm=out[-4:,2]+extra*np.array([-1.,1.,-1.,1.])
            self.actual+=np.clip(np.clip(target_nm,-1.2,1.2)-self.actual,-.12,.12)
            result=out.copy()
            result[-4:,2]=self.actual
            return result
    return Window

def start(headings,h):
    d,e=drift_score.angle_refs(headings,h)
    if len(d)<=5 or abs(e[0])>np.deg2rad(3):return None
    motion=np.zeros(len(d))
    motion[5:]=np.angle(np.exp(1j*(headings[:-5]-headings[5:])))
    test=(np.abs(motion)>.005)&(motion*d>0)&(d*e>0)
    large=(np.abs(d)>np.deg2rad(3.5))|((np.abs(d)>=np.deg2rad(2))&(np.abs(e)>np.deg2rad(3.5)))
    hits=np.flatnonzero(test&large)
    if len(hits):return int(hits[0])

def reconstruct(v,ob,xy,h):
    data=ob.copy()
    data[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
    u=drift_score.common('common',v,data,xy,h)
    i=start(ob[:,4],h)
    if i is None:return u
    d,e=drift_score.angle_refs(ob[:,4],h)
    spin=np.where((d*e>0)&(np.arange(len(d))<i+50),32*np.sign(d)*np.minimum(abs(d),abs(e)),0.)
    out=u.copy()
    for k in range(i,len(u)):
        goal=np.clip(u[k]+spin[k]*np.array([-1,1,-1,1]),-1.2,1.2)
        out[k]=np.clip(goal,out[k-1]-.12,out[k-1]+.12)
    require(np.allclose(out[i+70:],u[i+70:],atol=1e-10,rtol=0),'not released')
    return out

def trigger(x,variant,new):
    f=x['trace']
    require(m.sha(f)==x['record']['trace'],'original')
    with np.load(f.parent.parent/'monitor.npz') as a:cap=a['anchors'][80:,1].astype(bool)
    with np.load(f) as z:ob=z['observations']
    tasks=m.load(f.with_name('review.json'))['tasks']
    for i,j in np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2):
        step=int(ob[i,1])
        k=start(ob[i:j,4],tasks[step][2])
        if k is not None:return int(i+k)

def configure(stack,variant,new):
    def make(ms,sync):
        require(ms==100 and sync,'reference')
        return controller()
    stack.enter_context(patch.object(b.age,'delayed',make))

def options():
    ctx=ExitStack()
    ctx.enter_context(patch.object(after,'first',trigger))
    ctx.enter_context(patch.object(after,'dependencies',lambda v:[Path(__file__),PLAN,Path(drift_score.__file__)]))
    ctx.enter_context(patch.object(after,'install',configure))
    return ctx

def main(o,trained,out,n):
    with options():b.launch(o,trained,out,'pulse',n)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
