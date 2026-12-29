"""Do not evaluate the held-out grid here. Expose tail speed and heading sign by floor."""
import sys
from rate_damping import make
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from duration import dev,common,ROOT,problem
from measure import tl
from time_band import scenarios
from itertools import product

def run(x):
    label,key=x
    a=common(key,*make(label))
    fields='mode mu r n m status short_quiet quiet500 short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot cycle_rl_n clips pre wheel'.split()
    return dict(label=label,issue=int(problem(a)),g=key[4]if len(key)==6 else 1,**{k:a[k] for k in fields if k in a})
if __name__=='__main__':
    cases=dev()
    cases+=list(product(['angle','both'],[.5,.7,.9],[1.3,-1.3],[150],[14,25,50,75,100,125,150,175,200]))
    cases+=list(product(['fixed','waypoint'],[.5,.7,.9],[1.3,-1.3],[150],[1,7,45],[150]))
    cases=list(dict.fromkeys(cases))
    print('cases',len(cases),flush=True)
    allrows=[]
    with ProcessPoolExecutor(int(sys.argv[2]))as p:
        for name in sys.argv[3:]:
            rr=list(p.map(run,[(name,k)for k in cases]))
            allrows+=rr
            print(name,sum(r['issue']for r in rr),[round(max(abs(r[k])for r in rr if r['status']=='released'),4)for k in ('short_error','error','drift_after_1500_deg','clips')],sum(r.get('short_quiet',0)==0 for r in rr),flush=True)
    tl.table(ROOT/sys.argv[1],sorted(allrows,key=lambda x:x['status']!='released'))
