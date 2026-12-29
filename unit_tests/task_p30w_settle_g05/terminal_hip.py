"""Limit heading strain by interpolating the antisymmetric hip component at slow speed."""
from relief import Unwind,ROOT,trial,compare,Plan,problems,rows
from hold_guard import Guard
from core_v03.controller import FORE,Q_STAND,_smooth,LOW,MID,DT
from reverse import SLEW
import numpy as np,sys

class Center(Guard):
    formula='damped'
    onset=Plan.ceiling
    end=MID
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.braking and command[2]:
            speed=abs(self.velocity[2])
            weight=1.-_smooth((speed-self.end)/(self.onset-self.end))
            if not weight:return u
            hips=u[:4,0]
            skew=FORE@(hips-Q_STAND[:4])/4
            pos=FORE@(q[:4]-Q_STAND[:4])/4
            rate=FORE@dq[:4]/4
            servo=np.mean(u[:4,4]/u[:4,3])
            if self.formula=='center':adjust=skew
            if self.formula=='state':adjust=skew+pos
            if self.formula=='half':adjust=skew+.5*pos
            if self.formula=='time':adjust=skew+(DT/(servo+DT))*pos
            if self.formula=='damped':adjust=skew+pos+servo*rate
            if self.formula=='dissipate':adjust=skew+np.sign(pos)*max(0.,abs(pos)+np.sign(pos)*servo*rate)
            if self.formula=='capped':adjust=skew+np.clip(pos,-DT*LOW,DT*LOW)
            hips-=weight*FORE*adjust
        return u
class Approaching(Plan):
    taper='base'
    def next(self,omega,gravity,*,cancel=False):
        prior=getattr(self,'previous',self.ceiling)
        v=super().next(omega,gravity,cancel=cancel)
        if not v:return 0.
        if self.taper=='latch' and prior<self.ceiling-SLEW*DT:
            self.previous=min(self.previous,self.ceiling-SLEW*DT)
        if self.taper=='half':self.previous=min(self.previous,prior+.5*SLEW*DT)
        if self.taper=='no' and prior<=MID:self.previous=min(self.previous,prior)
        if self.taper=='low':self.previous=min(self.previous,max(prior,MID))
        return self.sign*self.previous

def one(job):
    arg,k=job
    Center.formula,step,Approaching.taper=arg.split('_')
    Center.onset=Plan.ceiling-int(step)*SLEW*DT
    d=trial(k,Center,Approaching)
    from time_band import problem
    return dict(config=arg,issue=int(problem(d)),**d)

def extend():
    extra=[]
    for filename in ('joints','add'):
        for r in rows(ROOT/'track'/(filename+'.csv')):
            if float(r['cycle_psi_dot'])>1.3 or float(r['cycle_wz'])>1.3 or int(r['pre']):
                extra.append((r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m'])))
    return list(dict.fromkeys(problems()+extra))

if __name__=='__main__':
    tests=sys.argv[2:] or [f'{m}_{j}_base' for m in ('center','time','state','dissipate')for j in ['0','2','4']]+[f'state_0_{r}'for r in ('latch','half','no','low')]
    compare(ROOT/sys.argv[1],extend(),tests,one,14)
