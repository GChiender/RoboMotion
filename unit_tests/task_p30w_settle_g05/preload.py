"""Inferred generalized load in the knee extension direction. Only a simulated command comparison."""
from equalize import run,reach,inspect,ROOT,grid,sim
from pressure import RawTurn,DT,LIVE,TURNS,_smooth
from swing_return import Landing
import equalize as eq
import sys,numpy as np

STATIC_PAIR=57.2697625*9.81/2

def load_adjust(u,gravity,q,dq,weight,kind,cap):
    h,j=reach(q,gravity)
    where=(2,1) if kind.endswith('two') else (2,)
    for i in where:
        block=u[[4+i,8+i]]
        joint=q[[4+i,8+i]]
        v=dq[[4+i,8+i]]
        goal,vel,ff,p,d,_=block.T
        force=ff+p*(goal-joint-.002*v)+d*(vel-v)
        direction=np.array([-.5,1.])
        excess=force@direction-cap*max(j[i],.1)
        if excess>0:
            if kind.startswith('axial'):
                u[[4+i,8+i],0]-=weight*direction*excess/(p@(direction**2))
            else:
                u[8+i,0]-=weight*excess/p[1]

class Spring(Landing):
    design='once_axialone'
    variant='predict'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if not self.motion_ticks or command[2]>=0 or self.entry_rate<LIVE-1e-8:
            return RawTurn._analytic(self,omega,gravity,q,dq,command,mode)
        how,kind=self.design.split('_')
        self.variant='once_predict' if how=='single' else 'predict'
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        t=self.phase
        gate=_smooth((t-.05)/.225)*(1.-_smooth((t-.5)/.225))
        if how in ('once','single','three'):
            gate*=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        if gate:
            load_adjust(u,gravity,q,dq,gate,kind,STATIC_PAIR*(2./3 if how in ('three','follow') else 1.))
        return u
if __name__=='__main__':
    eq.Pair=Spring
    labels=sys.argv[3:]or [a+'_'+b for a in ('once','single','full','three','follow')for b in ('axialone','kneeone','axialtwo','kneetwo')]
    run(ROOT/sys.argv[1],int(sys.argv[2]),labels)
