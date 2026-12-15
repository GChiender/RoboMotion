"""Generate the exact earlier snapshots; no recorded positions enter the plant after seed."""
import copy
from collections import defaultdict
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_driveclock import calibrate as old
from s2r_driveclock.plant import predict,held,STEP,MS,require,WHEELS,real,lat
from s2r_driveclock.metrics import output
from s2r_driveclock.context import HERE as BASE
from s2r_driveclock.recording import extract,records,sha
from .context import PREV
from .motor import Filter,change

def check():
    require(sha(BASE.parent/'SHA256SUMS')==PREV,'changed base')
    for file in ['预测.csv','逐次.csv']:
        path=BASE/'迁移'/file
        require(sha(path)+'  '+str(path.relative_to(BASE.parents[2]))+'\n' in (BASE.parent/'SHA256SUMS').read_text(),'source')

def session(parts):
    if parts is not None:
        key,_,_,r,a,p,_,events=parts
        return key,r,a,p,[(key,events)]
    def defer(k,r,a,p,segments,grid):return k,r,a,p,segments
    with patch.object(old,'branch',defer):return old.d(())

def prepare(parts):
    key,r,a,p,segments=session(parts)
    mt=r['raw_target_send_ns']
    picks={(mt[k]-16*MS-a['t'][0])//STEP for _,events in segments for k,j in events}
    z,state,previous=predict(key,r,a,picks)
    ref,=(s for s in real.load_rows(BASE/'迁移/预测.csv') if s['key']==key)
    require(previous==int(ref['previous'])<a['t'][0] and ref['state']==real.fingerprint(z['history']) and
            ref['mit']==real.fingerprint(z['mit']) and ref['cmd']==real.fingerprint(r['cmd_t'],r['cmd']),'trajectory drift')
    tape=r['raw_target'][:,p,:6]
    for name,events in segments:
        group=defaultdict(list)
        for k,j in events:group[k].append(j)
        for k,ids in group.items():
            t0=mt[k]
            start=int((t0-16*MS-a['t'][0])//STEP)
            clock=a['t'][0]+(start+np.arange(72))*STEP
            jt=r['send_ns']
            i,h=jt.searchsorted([t0-14*MS,t0+19*MS])
            rel=jt[i:h]-t0
            ix=clock.searchsorted(jt[i:h],'right')-1
            require(ix.min()>=0 and (jt[i:h]-clock[ix]).max()<STEP,'alignment')
            sl=slice(k-18,k+13)
            tx=mt[sl]
            require(tx[18]==t0 and tx[0]<=clock[0]-6*MS and tx[-1]>=clock[-1] and np.diff(tx).max()<=4*MS,'tape')
            delta=tape[k,12:,1]-tape[k-1,12:,1]
            yield Segment(name,ids,tx,tape[sl],clock,state['world'],state[start],rel,ix,
                          r['dq'][i:h][:,p[-4:]],delta)

class Segment:
    def __init__(self,name,ids,tx,tape,clock,world,start,rel,ix,obs,delta):
        self.name=name
        self.ids=ids
        self.tx=tx
        self.tape=tape
        self.clock=clock
        self.world=world
        self.start=start
        self.t=rel
        self.index=ix
        self.real=obs
        self.delta=delta
        self.pre=rel.searchsorted(0)-1
        self.mask=(rel>=0)&(rel<16*MS)
        self.stamp=int(tx[18])
        self.cache={}

    def run(self,arm,cold=False,cut=None):
        lag,tau=arm
        if (lag,cut) not in self.cache:
            tape=self.tape if not cut else change(self.tape,18,cut[0]+12,cut[1])
            delay=np.repeat([4*MS,0,int(lag*MS)],[4,8,4]).astype(np.int64)
            self.cache[lag,cut]=held(self.tx,tape,self.clock,delay)
        return integrate(self.world,self.start,self.cache[lag,cut],tau,cold)

def integrate(w,start,u,tau,cold):
    d=copy.copy(start)
    f=Filter(tau,cold)
    trace=np.empty((len(u),4))
    caps=np.minimum(u[:,:,5],w.limit)
    require((caps>0).all() and np.all(caps[:,12:]==caps[0,12:]),'limit')
    for i,target in enumerate(u):
        q,v,ff,kp,kd,_=target.T
        pos=d.qpos[w.qi]
        vel=d.qvel[w.vi]
        trace[i]=vel[12:]
        action=np.clip(ff+kp*(q-pos)+kd*(v-vel),-caps[i],caps[i])
        action[12:]=f.step(action[12:])
        d.ctrl[w.ai]=action
        mj.mj_step(w.model,d)
    require(not any(n.number for n in d.warning) and np.isfinite(trace).all(),'physics')
    return trace
