"""Compare steady and approach loading under unchanged effort and gravity."""
import equalize as eq,sys
from preload import load_adjust,STATIC_PAIR
from pressure import RawTurn,DT,LIVE,TURNS,_smooth
from swing_return import Landing
from measure import ROOT
class Quarter(Landing):
    design='once_kneeone'
    variant='predict'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.entry_rate<LIVE-1e-8 or not self.motion_ticks or command[2]>=0:
            return RawTurn._analytic(self,omega,gravity,q,dq,command,mode)
        im,kind=self.design.split('_')
        self.variant='once_predict' if im=='short' else 'predict'
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        t=self.phase
        rise=_smooth((t-.05)/.225)
        fade=1.-_smooth((t-.5)/.225)
        gain=rise*fade
        if im!='full':
            gain*=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        if gain:
            n=2+2*fade if im=='settle'else 4
            load_adjust(u,gravity,q,dq,gain,kind,STATIC_PAIR*2/n)
        return u
if __name__=='__main__':
    eq.Pair=Quarter
    names=sys.argv[3:]or [f'{a}_{b}'for a in ('once','short','settle','full')for b in ('axialone','kneeone','axialtwo','kneetwo')]
    keys=[('step',.9,-1.3,n,g,1,150)for n in (150,155,160)for g in (2,3,4)]
    eq.run(ROOT/sys.argv[1],int(sys.argv[2]),names,keys=keys)
