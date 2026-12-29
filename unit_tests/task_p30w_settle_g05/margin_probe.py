"""Check a small and specified mechanical family for robust reserve in the 4 s tail."""
from duration import dev,ROOT,compare,common,problem
from unloaded import Unloaded,Approach
from core_v03.controller import MID,LOW,DT
from itertools import product
from measure import rows
import sys
def near():
    keys={}
    for r in dev():
        keys[r]=1
    for p in ('resting_hips','agreement'):
        for f in (ROOT/p).glob('*.csv'):
            if f.name.startswith('same_'):continue
            for d in rows(f):
                if max(abs(float(d[k]))for k in ('short_error','error'))>1.75:
                    keys[d['mode'],float(d['mu']),float(d['r']),int(d['n']),int(d['m'])]=1
    return list(keys)
def factory(label):
    class Weight(Unloaded):
        def step(self,omega,gravity,q,dq,command,mode='walk'):
            u=super().step(omega,gravity,q,dq,command,mode)
            if label=='impedance':
                tau=u[0,4]/u[0,3]
                self.hip_forecast*=tau/(tau+2*DT)/.75
            elif label=='servo':
                tau=u[0,4]/u[0,3]
                self.hip_forecast*=DT/(tau+DT)/.75
            elif label=='single':self.hip_forecast=self.previous_skew*.5
            else:self.hip_forecast*=float(label)/.75
            return u
    c=Weight()
    return (lambda:c),(lambda target:Approach(target,c))
def single(job):
    name,k=job
    d=common(k,*factory(name))
    cols='mode mu r n m status active_s short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot clips cycle_rl_n cycle_rl_20n pre wheel quiet500 short_quiet'.split()
    return dict(config=name,issue=int(problem(d)),gap=k[4]if len(k)==6 else 1,**{s:d[s]for s in cols if s in d})
if __name__=='__main__':
    sequence=near()
    print(len(sequence),flush=True)
    compare(ROOT/sys.argv[1],sequence,sys.argv[2:]or ['0.5','servo','impedance','single'],single,7)
