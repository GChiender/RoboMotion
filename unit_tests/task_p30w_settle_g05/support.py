"""Counterfactuals, each replays the exact raw and accepted references."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np,sys
from core_v03.controller import DT,YAW_CAP,MID,LOW,SIDE,TRACK,ROLL,_smooth,TURNS,Q_STAND
from measure import Contact,straight,tl,ROOT
from reverse import SLEW

class Override(Contact):
    label='baseline'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        self.source=(self.blend,self.integral,self.scale,self.angle,self.age,self.anchor)
        return super().step(omega,gravity,q,dq,command,mode)

    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.edge and self.active and not self.rested and not self.ramped:
            blend,integ,scale,angle,age,anchor=self.source
            f=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            if self.label=='blend': self.blend=f*scale*blend
            if self.label=='anchor': self.scale=scale
            if self.label=='both': self.scale=scale;self.blend=f*blend
            if self.label=='pi': self.integral=integ*f
            if self.label=='clock':self.origin=-1;self.angle=angle
            if self.label=='clockblend':self.origin=-1;self.angle=angle;self.blend=blend*scale*f
            if self.label=='partial':self.blend=DT*TURNS[-1][0]*f*blend*scale
        prev=self.previous_pitch.copy()
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and not self.ramped:
            if self.label in ('pitch','transfer') and self.age<=1.:
                u[4:12,0]+=0.5*(prev-u[4:12,0])*(1-_smooth(self.age))
            if self.label in ('diagonal','knee','late','transfer'):
                t=self.phase
                j=np.array([9,10]if self.label=='diagonal'else[10])
                tau=u[j,4]/u[j,3]
                a=(0.5 if self.label=='late' else .275)
                gate=_smooth((t-a)/(.725-a))*(1-_smooth((t-.725)/.225))
                u[j,0]-=gate*(DT*tau/(DT+tau))*np.maximum(dq[j],0.)
        return u

def run(job):
    label,k=job
    Override.label=label
    try:
        return dict(name=label,**straight(k,Override))
    except (ValueError, AssertionError) as e:
        print(label,k,repr(e))
        return None
def table(path,labels,keys):
    with ProcessPoolExecutor(18) as pool:
        res=list(pool.map(run,product(labels,keys)))
    tl.table(path,[r for r in res if r])
    for label in labels:
        s=[r for r in res if r and r['name']==label]
        if s:print(label,len(s),[(round(d['error'],1),round(d['rl_n']),round(d['rl_20n']))for d in s[:3]],*[round(max(abs(d[k])for d in s),2)for k in ('error','rl_n','rl_20n','rl_early','all_n','wz','peak_xy','clips','pre','wheel')])
if __name__=='__main__':
    keys=[('step',mu,-1.3,150,g,1,150)for mu in (.9,.7,.5)for g in (2,3,4,5,6)]
    labels='baseline blend anchor both pi clock clockblend partial pitch diagonal knee late transfer'.split()
    table(ROOT/sys.argv[1],labels,keys)
