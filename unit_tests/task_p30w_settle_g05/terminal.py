"""Load diagnostic using delayed proprioception, never contact forces in the controller."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
from measure import angle,tl,ROOT
from settle import Budget
from arc import Limited,AimPlan
from core_v03.controller import DT,LOW,MID,YAW_CAP,SIDE,FORE,ROLL,TRACK,Q_STAND,_smooth,TURNS
from core_v02.controller import DIAGONAL
from reverse import SLEW, brake_arc

class Terminal(Budget, Limited):
    label='base'
    tip=None
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if not command[2] and self.braking and mode=='stand' and Terminal.tip is None:
            Terminal.tip=dict(hip=FORE@(q[:4]-Q_STAND[:4])/4,vhip=FORE@dq[:4]/4,w0=omega[2],integ=self.integral,phase=self.phase)
        if self.weight and command[2]:
            s=self.label
            if s in ['lift','legs','all','nohip','swing','lift2','diag']:
                j=slice(0,12)if s=='all' else slice(4,12)
                if s in ('lift','legs','all','nohip'):
                    extra=1. if s!='legs' else .5
                    if self.weight<1:
                        u[j,0]+=(u[j,0]-Q_STAND[j])*self.weight/(1-self.weight)*extra
                if s=='nohip':u[:4,0]=Q_STAND[:4]
                if s in ('swing','lift2','diag'):
                    t=(self.phase+DIAGONAL)%1.
                    h=np.sin(np.pi*np.maximum(0,(t-.55)/.45))**2
                    lift=self.blend*self.weight*.038*h
                    if s=='swing':lift*=np.sqrt(abs(self.velocity[2])/YAW_CAP)
                    if s=='diag':lift*=abs(self.velocity[2])/self.ceiling
                    bend=np.arccos(np.cos(.79)-lift/.64)-.79
                    u[4:8,0]+=bend;u[8:12,0]-=2*bend
            if s in ('hipunwind','hiphold','mid'):
                h=FORE@(q[:4]-Q_STAND[:4])/4.
                u[:4,0]+=self.weight*FORE*h*({'hiphold':1.,'hipunwind':-1.,'mid':-.5}[s])
        return u
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.weight and self.label in ('early','nolast','dissipate','sticky','feedback','both','kinetic','more','half'):
            v=u[12:,1]
            z=omega[2]
            g=0.
            if not command[2]:
                if self.label in ('dissipate','sticky','both','kinetic'):
                    g=3. if self.label=='dissipate' else 6.
                    if self.label=='kinetic':g*=1-_smooth(abs(z)/MID)
            else:
                if self.label in ('early','both'):g=-3.
                if self.label in ('feedback','half'):
                    g=-3.*(1-_smooth(abs(z)/LOW))*(.5 if self.label=='half' else 1.)
                if self.label=='more':g=1.5
                if self.label=='nolast':g=-3.*self.weight
            diff=SIDE*TRACK*ROLL*g*self.weight*z
            v+=np.sign(diff)*np.minimum(abs(diff),max(0.,np.min(15.-TRACK*ROLL*DT*SLEW-np.sign(diff)*v)))
        return u

def run(args):
    label,key=args
    Terminal.label=label;Terminal.tip=None
    try:
        d=angle(key,Terminal,AimPlan)
        return dict(name=label,**d,**Terminal.tip)
    except Exception as e:
        print(args,repr(e),flush=True)
        return None

def table(path,labels,keys,fn=run):
    with ProcessPoolExecutor(19)as p:
        data=list(p.map(fn,product(labels,keys)))
    tl.table(path,[r for r in data if r])
    for s in labels:
        rows=[r for r in data if r and r['name']==s]
        if rows:
            print(s,len(rows),'worst',*[round(float(max(abs(r[k])for r in rows)),3)for k in ('error','tail_deg','cycle_wz','cycle_rl_n','clips','pre','wheel')],'bad',sum(abs(r['error'])>2 or not r['quiet500'] or r['status']!='released' for r in rows),'first2',*[round(float(d['error']),3)for d in rows[:2]],flush=True)

def critical():
    return [('angle',.9,1.3,150,m) for m in (175,75,100,125,200)]+[('both',mu,r,n,m) for mu in (.8,.9) for n,m in [(159,26),(150,50),(174,75)]for r in (-1.3,1.3)]+[('both',.5,-1.3,161,50)]
if __name__=='__main__':
    names='base lift legs all nohip swing lift2 diag hipunwind hiphold mid early nolast dissipate sticky feedback both kinetic more half'.split()
    table(ROOT/sys.argv[1],names,critical())
