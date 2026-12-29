"""Use front/back hip deflection only from the previous feedback tick as a release preview."""
import sys, numpy as np
from core_v03.controller import DT,LOW,MID,Q_STAND,FORE,_smooth
from closure import collect,common,compare,ROOT,Plan,problem,Combined

def pair(variant,base,lead):
    class Reference:
        heading=rate=0.
    feedback=Reference()
    class Preview(Combined):
        formula='time'
        def step(self,omega,gravity,q,dq,command,mode='walk'):
            feedback.heading=(FORE@(q[:4]-Q_STAND[:4]))*.447/(4*.3015)
            feedback.rate=(FORE@dq[:4])*.447/(4*.3015)
            return super().step(omega,gravity,q,dq,command,mode)
    class Arm(Plan):
        def next(self,omega,gravity,*,cancel=False):
            target=self.target
            if self.status=='running' and self.last is not None:
                dist=self.sign*(target-self.angle)
                rate=max(0.,self.sign*self.last)
                if variant in ('angle','wide'):
                    band=self.horizon*(LOW if variant=='angle' else MID)
                    weight=1.-_smooth((dist-band)/band)
                elif variant=='speed':
                    weight=1.-_smooth((getattr(self,'previous',self.ceiling)-LOW)/(MID-LOW))
                elif variant=='both':
                    band=self.horizon*MID
                    weight=(1.-_smooth((dist-band)/band))*(1.-_smooth((rate-MID)/MID))
                elif variant=='limited':
                    weight=1.-_smooth((dist-LOW*DT)/(self.horizon*LOW))
                else:raise ValueError('preview mode')
                theta=feedback.heading+lead*DT*feedback.rate
                self.target-=weight*base*np.clip(theta,-LOW*self.horizon,LOW*self.horizon)
            try:return super().next(omega,gravity,cancel=cancel)
            finally:self.target=target
    return Preview,Arm

def call(job):
    arg,k=job
    variant,base,lead=arg.split('_')
    d=common(k,*pair(variant,float(base),float(lead)))
    cols='mode mu r n m status short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot clips cycle_rl_n cycle_rl_20n pre wheel quiet500 short_quiet'.split()
    return dict(config=arg,issue=int(problem(d)),gap=k[4]if len(k)==6 else 1,**{s:d[s]for s in cols if s in d})
if __name__=='__main__':
    tests=sys.argv[2:]or [f'{s}_{b}_{l}' for s in ('angle','wide','speed','both','limited')for b,l in ((1,1),(.5,0))]
    compare(ROOT/sys.argv[1],collect(),tests,call,10)
