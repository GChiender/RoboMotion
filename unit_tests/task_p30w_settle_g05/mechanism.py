"""One-component tests. Diagnostic variants, not release code."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from measure import angle,straight,Limited,AimPlan,Contact,tl,ROOT
from core_v03.controller import FORE, SIDE, TRACK, Q_STAND, ROLL, DT, MID, LOW, _smooth
from reverse import brake_arc,SLEW

class Unwind(Limited):
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if not command[2] and not self.blend and self.weight:
            if not hasattr(self,'gain_shift'):
                self.gain_shift=((1-415/1000)*(q[:4]-Q_STAND[:4])+(52-30)*dq[:4]/1000)
                self.transfer_left=1.
            u[:4,0]+=self.gain_shift*_smooth(self.transfer_left)
            self.transfer_left=max(self.transfer_left-.08,0.)
        return u

class Lift(Limited):
    frac=1.
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if 0.<self.weight<1. and command[2]:
            u[4:12,0]+=(u[4:12,0]-Q_STAND[4:12])*(self.frac*self.weight/(1-self.weight))
        return u

class Damping(Limited):
    def step(self,omega,gravity,q,dq,command,mode="walk"):
        u=super().step(omega,gravity,q,dq,command,mode)
        if not command[2] and self.weight and self.blend:
            x=u[12:,1]
            d=SIDE*TRACK*ROLL*3.*omega[2]*self.weight*(1-self.blend)
            x+=np.sign(d)*np.minimum(abs(d),max(0.,np.min(15.-TRACK*ROLL*DT*SLEW-np.sign(d)*x)))
        return u

class SlowEnd(AimPlan):
    terminal=LOW/2
    residual=brake_arc(terminal)

class Early(AimPlan):
    terminal=MID
    residual=brake_arc(terminal)

class Keep(Contact):
    def step(self,omega,gravity,q,dq,command,mode="walk"):
        if self.gap and mode=='walk' and command[2]<-MID and self.previous_request < -MID and self.velocity[2]<-MID and not any(command[:2]) and not any(self.velocity[:2]):
            self.gap=0
        return super().step(omega,gravity,q,dq,command,mode)

def run(args):
    variant,key=args
    try:
        if key[0]=='step':
            d=straight(key,Keep if variant=='carry' else Contact)
        else:
            cls={'damping':Damping,'gain':Unwind,'lift':Lift}.get(variant,Limited)
            plan={'mid':Early,'low2':SlowEnd}.get(variant,AimPlan)
            d=angle(key,cls,plan)
        return dict(variant=variant,**d)
    except Exception as exc:
        print(args,repr(exc),flush=True)
        return None

def report(path,variants,keys):
    with ProcessPoolExecutor(16) as pool:
        rows=list(pool.map(run,[(name,k) for name in variants for k in keys]))
    tl.table(path,[r for r in rows if r])
    for name in variants:
        r=[d for d in rows if d and d['variant']==name]
        if r:
            print(name, len(r),[(round(float(d['error']),2),round(float(d.get('tail_deg',d['rl_n'])),2))for d in r[:7]],'max',[round(max(abs(d[k]) for d in r),3)for k in ['error','cycle_wz','rl_n','rl_20n','clips','pre','wheel']], 'quiet',sum(d['quiet500']for d in r))

if __name__=='__main__':
    keys=[('angle',.9,1.3,150,m) for m in (175,75,100,125,200)]+[('both',mu,r,n,m) for mu in (.8,.9) for n,m in [(159,26),(150,50),(174,75)]for r in (-1.3,1.3)]
    dest=ROOT/sys.argv[1];dest.mkdir()
    report(dest/'component_angle.csv',['original','damping','gain','lift','low2','mid'],keys)

    report(dest/'component_phase.csv',['original','carry'],[('step',mu,-1.3,150,g,1,150)for mu in (.9,.7,.5) for g in range(1,11)])
