"""S1 explore continuous changes in support, wheel damping and braking look-ahead."""
from core_v03.controller import _smooth
from terminal import *
from core_v01.controller import REF
from measure import sim
from mechanism import SlowEnd

class Mix(Terminal):
    end_damping='base'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if mode=='stand' and self.weight and not command[2]:
            if self.end_damping in ('double','add','limited','guard','taper','damp'):
                g=3. if self.end_damping=='add' else 6.
                if self.end_damping=='limited':g*=1-_smooth(abs(omega[2])/MID)
                if self.end_damping=='guard':g*=1-_smooth((abs(omega[2])-LOW)/MID)
                if self.end_damping=='taper':g*=1-self.blend
                if self.end_damping=='damp':g*=1-_smooth(abs(omega[2])/self.ceiling)
                x=u[12:,1]
                b=SIDE*TRACK*ROLL*omega[2]*g*self.weight
                x+=np.sign(b)*np.minimum(abs(b),max(0.,np.min(15.-TRACK*ROLL*DT*SLEW-np.sign(b)*x)))
        return u

class Slower(AimPlan):
    horizon=2*AimPlan.horizon

class Faster(AimPlan):
    horizon=AimPlan.horizon/2

def run_mix(job):
    s,key=job
    Mix.label,Mix.end_damping,timing=s.split('-')
    plan={'long':Slower,'half':SlowEnd,'short':Faster,'normal':AimPlan}[timing]
    Terminal.tip=None
    try:
        d=angle(key,Mix,plan)
        return dict(name=s,**d,**Terminal.tip)
    except Exception as e:
        print(job,repr(e),flush=True)
        return None
if __name__=='__main__':
    labels=[f'{s}-{g}-normal'for s in ('lift','lift2','all')for g in ('double','add','guard','taper')]+[f'lift-double-{t}' for t in ('long','short','half')]
    table(ROOT/sys.argv[1],labels,critical(),run_mix)
