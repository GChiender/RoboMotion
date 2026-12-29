"""Use a progressive desired share through the touchdown transition."""
import sys
import equalize as eq
from pressure import RawTurn,DT,LIVE,TURNS,_smooth
from measure import ROOT
from preload import load_adjust,STATIC_PAIR
class SupportRise(RawTurn):
    design='brief_swing'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.entry_rate<LIVE-1.e-8 or not self.motion_ticks or command[2]>=0:return u
        approach,form=self.design.split('_')
        t=self.phase
        rise=_smooth((t-.05)/.225)
        gate=rise*(1.-_smooth((t-.5)/.225))
        scale=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        tau=u[10,4]/u[10,3]
        amount=max(0.,u[10,0]-q[10],DT*dq[10])
        v=max(0.,dq[10],(u[10,0]-q[10])/(tau+DT))
        back=DT*tau/(DT+tau)*v
        init=amount*tau/(tau+DT)
        if approach=='predict':u[10,0]-=gate*scale*back
        elif approach=='brief':u[10,0]-=gate*scale*init
        elif approach=='steady':u[10,0]-=gate*back
        elif approach=='handoff':u[10,0]-=gate*back+gate*scale*(init-back)
        elif approach!='static':raise KeyError('unknown smoothing')
        if scale and rise:
            release=1.-_smooth((t-.5)/.45)
            if form=='swing':cap=_smooth((t-.275)/.45)
            elif form=='land':cap=_smooth((t-.5)/.225)
            elif form=='firm':cap=.5*_smooth((t-.275)/.45)
            elif form=='diagonal':cap=_smooth((t-.5)/.45)
            elif form=='half':cap=.5*_smooth((t-.275)/.225)
            elif form=='static':cap=.5
            else:raise KeyError(form)
            load_adjust(u,gravity,q,dq,rise*release*scale,'kneeone',STATIC_PAIR*cap)
        return u
if __name__=='__main__':
    eq.Pair=SupportRise
    names=sys.argv[3:]or [f'{a}_{b}'for a in ('brief','handoff','steady','predict','static')for b in ('swing','land','firm','diagonal','half','static')]
    keys=[('step',.9,-1.3,n,g,1,150)for n in (150,160)for g in (2,3,4)]
    eq.run(ROOT/sys.argv[1],int(sys.argv[2]),names,keys=keys)
