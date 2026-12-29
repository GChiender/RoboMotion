"""Which time window needs torso attitude support? Keep the original rate request."""
import sys
from carry import Live,ROOT,straight,study
from suspension import balance
from core_v03.controller import DT, TURNS, MID, YAW_CAP, _smooth

class Stage(Live):
    mode_name='both-full'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        target,style=self.mode_name.split('-')
        last=self.velocity[2]
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        restarting=self.carried and target not in ('before',)
        gap=mode=='walk' and command[2]==0 and self.prior_peak>MID and self.velocity[2]<-MID and target in ('before','both','long','all','power')
        if restarting or gap:
            progress=max(0.,(self.carried-1)*DT*TURNS[-1][0]) if restarting else 0.
            gate=1-_smooth(progress-(2 if target in ('long','late')else 1))
            if target in ('all','keep'):gate=1.
            if target=='power':gate*=1./max(self.scale,.5)
            if gate:balance(u,omega,gravity,q,dq,style,gate)
        return u

def run(args):
    label,k=args
    Stage.mode_name=label
    try:return dict(name=label,status='ok',**straight(k,Stage))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    names=['before-full','both-level','both-full','both-lead','both-pd','long-full','all-full','power-full','late-full','keep-full','all-level','long-level']
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4,5)for n in (150,154,155,156,162,168,170,171,172)]
    study(ROOT/sys.argv[1],names,keys,run)
