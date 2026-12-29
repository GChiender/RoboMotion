"""Modulate commanded extension only. Test first-order spring smoothing with identical gains."""
import sys
from pressure import RawTurn,LIVE,DT,TURNS,_smooth
from measure import ROOT
from preload import load_adjust,STATIC_PAIR
import equalize as eq
class DelaySpring(RawTurn):
    design='implicit_none'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.entry_rate<LIVE-1.e-8 or not self.motion_ticks or command[2]>=0:return u
        approach,form=self.design.split('_')
        t=self.phase
        rise=_smooth((t-.05)/.225)
        gate=rise*(1.-_smooth((t-.5)/.225))
        contact=gate*(1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.))
        tau=u[10,4]/u[10,3]
        amount=max(0.,u[10,0]-q[10],DT*dq[10])
        v=max(0.,dq[10],(u[10,0]-q[10])/(tau+DT))
        back=DT*tau/(DT+tau)*v
        if approach=='implicit':u[10,0]-=gate*amount*tau/(tau+DT)
        elif approach=='brief':u[10,0]-=contact*amount*tau/(tau+DT)
        elif approach=='lead':u[10,0]-=gate*max(0.,u[10,0]-q[10]-.5*DT*dq[10])*tau/(tau+DT)
        elif approach=='handoff':u[10,0]-=gate*back+contact*(amount*tau/(tau+DT)-back)
        elif approach=='smooth':u[10,0]-=gate*amount*DT/(tau+DT)
        elif approach=='slow':u[10,0]-=gate*back
        if form=='none':return u
        if form=='share':
            load_adjust(u,gravity,q,dq,contact,'kneeone',STATIC_PAIR*2./3.)
        elif form=='four':
            load_adjust(u,gravity,q,dq,contact,'kneeone',STATIC_PAIR/2.)
        elif form=='return':
            load_adjust(u,gravity,q,dq,rise*(1.-_smooth((t-.5)/.45))*(1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)),'kneeone',STATIC_PAIR/2.)
        else:raise ValueError(form)
        return u
if __name__=='__main__':
    eq.Pair=DelaySpring
    names=sys.argv[3:]or [f'{a}_{b}'for a in ('implicit','handoff','smooth','brief','lead','slow')for b in ('none','share','four','return')]
    keys=[('step',.9,-1.3,n,g,1,150)for n in (150,160)for g in (2,3,4)]
    eq.run(ROOT/sys.argv[1],int(sys.argv[2]),names,keys=keys)
