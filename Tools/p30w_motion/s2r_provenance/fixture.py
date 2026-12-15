"""Emit simulated measurement packets at the source. No event labels reach the checks."""
import numpy as np
from . import stereo,guard

START=-3180
TRIALS=('legacy','retransmit','resequence','restamp','ref_loss','ref_replay','wrong_epoch','cofreeze','occluded')

def header(name,i,t):
    is_local=name=='odometer'
    return dict(stream=name,epoch='survey-v1',seq=i,sample=t,generated=t+(0 if is_local else 40),
        received=t+(0 if is_local else 60),error=0 if is_local else 4)

def encode(m):
    return [m[k] for k in ('seq','sample','generated','received','error')]+[int(m['epoch']=='survey-v1')]

def decode(row,name,data):
    a,b,c,d,e,ok=map(int,row)
    return dict(stream=name,epoch='survey-v1' if ok else 'new_origin',seq=a,sample=b,generated=c,
        received=d,error=e,data=data)

def noisy(x,generator,sigma):
    return np.rint((x+generator.normal(0,sigma,x.shape))*16)/16

class Capture:
    def __init__(self,center,mode,seed,sigma=.10):
        self.gate=guard.Gate(center)
        self.mode=mode
        self.center=center
        self.rng=np.random.default_rng(seed)
        self.sigma=sigma
        self.pending={}
        self.freeze=self.oldest=self.trigger=self.alarm=None
        self.local=[];self.eyes=[];self.points=[];self.log=[]

    def tick(self,t,xy,pose,start):
        if start and self.trigger is None:self.trigger=t
        idx=(t-START)//20
        if t!=START+len(self.log)*20:raise ValueError('irregular stream')
        loc=header('odometer',idx,t)
        loc['data']=[round(float(h),3) for h in xy]
        active=self.trigger is not None
        if active and self.freeze is None:
            self.freeze=loc.copy()
            self.oldest=pose.copy()
        if active and self.mode in ('retransmit','resequence'):
            loc=dict(self.freeze,received=t)
            if self.mode=='resequence':loc.update(seq=idx,generated=t)
        if idx%2==0:
            delivery=t+60
            ref=header('pair',idx//2,t)
            if active and self.mode=='wrong_epoch':ref['epoch']='new_origin'
            if active and self.mode=='ref_replay':ref['seq']-=1
            use=self.oldest if active and self.mode=='cofreeze' else pose
            uv=noisy(stereo.project(self.center,use),self.rng,self.sigma)
            if active and self.mode=='occluded':uv[0,0]=[-1,-1]
            ref['data']=uv
            if not (active and self.mode=='ref_loss'):
                self.pending[delivery]=ref
        packet=self.pending.pop(t,None)
        self.local.append([t,*encode(loc),*loc['data']])
        if packet is not None:
            self.eyes.append([t,*encode(packet)])
            self.points.append(packet['data'])
        cause=self.gate.step(t,loc,packet)
        if cause and self.alarm is None:self.alarm=t
        self.log.append([t,self.gate.seen,int(bool(cause)),self.gate.error if self.gate.error is not None else -1,
                self.gate.average if self.gate.average is not None else -1])
        return None if self.mode=='legacy' else cause

    def save(self,dest):
        with dest.open('xb') as f:
            np.savez_compressed(f,local=self.local,reference=np.asarray(self.eyes,dtype=np.int64),
                corners=self.points,checks=self.log,center=self.center)
