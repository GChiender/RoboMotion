import numpy as np
from itertools import product
CANDIDATES=tuple(product((0,2,4,5.5),(0,1,2,4,8)))
FIT=('左横移_003','左横移_005')

class Filter:
    """ZOH, force integral over a 0.5 ms substep. State is the end torque."""
    def __init__(self,tau,cold=False):
        if tau not in (0,1,2,4,8):raise ValueError('unsupported time constant')
        self.state=np.zeros(4) if cold else None
        self.beta=-np.expm1(-.5/tau) if tau else 1.
        self.area=self.beta*tau/.5

    def step(self,target):
        if not self.area:return target
        if self.state is None:
            self.state=target.copy()
            return target
        diff=target-self.state
        self.state+=self.beta*diff
        return target-self.area*diff

def select(entries):
    keys={(row['clip'],row['lag'],row['tau']) for row in entries}
    if len(keys)!=len(entries) or keys!={(k,d,t) for k in FIT for d,t in CANDIDATES}:
        raise ValueError('unexpected development set')
    for key in FIT:
        den={(r['events'],r['samples']) for r in entries if r['clip']==key}
        if len(den)!=1 or min(next(iter(den)))<=0:raise ValueError('sample mismatch')
    if not all(0<=r['rmse']<np.inf for r in entries):raise ValueError('invalid score')
    def order(pair):
        d,t=pair
        return sum(r['rmse'] for r in entries if (r['lag'],r['tau'])==pair),t,d
    return tuple(min(options,key=order) for options in
          (CANDIDATES,[p for p in CANDIDATES if not p[1]],[p for p in CANDIDATES if p[1]]))

def change(u,k,axis,arm):
    if u.shape[1:]!=(16,6) or not 0<k<len(u) or not 12<=axis<16 or arm not in ('none','without','only'):
        raise ValueError('intervention')
    v=u.copy()
    cols=np.arange(16)
    mask={'none':cols>=0,'without':cols==axis,'only':cols!=axis}[arm]
    v[k:,mask]=u[k-1,mask]
    return v
