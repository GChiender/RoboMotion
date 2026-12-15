"""Fixed choice set for the gyro intervention. No sequence name enters update()."""
import math
import numpy as np

CANDIDATES={'xyz25':(.25,.25,.25),'xyz50':(.5,.5,.5),'z25':(0.,0.,.25),'z50':(0.,0.,.5)}
DIAGNOSTIC={'xy_first':(1.,1.,0.),'z_first':(0.,0.,1.)}
TOLERANCE=1.005


def update(arm,old,observed):
    gain=CANDIDATES.get(arm,DIAGNOSTIC.get(arm))
    if gain is None or np.shape(old)!=(3,) or np.shape(observed)!=(3,) or not np.isfinite([old,observed]).all():
        raise ValueError('axis or gain')
    return np.where(np.array(gain)==1.,observed,old+np.multiply(gain,observed-old))


def pick(rows):
    by_arm={v['arm']:v for v in rows}
    if (len(by_arm)!=len(rows) or set(by_arm)!={'base',*CANDIDATES} or
            any(not math.isfinite(v[k]) or v[k]<0 for v in rows for k in ('mae','worst_ratio'))):
        raise ValueError('incomplete C matrix')
    def rank(arm):return by_arm[arm]['mae'],CANDIDATES[arm][2],CANDIDATES[arm][0]
    ok=[a for a in CANDIDATES if by_arm[a]['worst_ratio']<=TOLERANCE and by_arm[a]['mae']<by_arm['base']['mae']]
    choice=min(ok,key=rank) if ok else 'base'
    candidate=choice if ok else min(CANDIDATES,key=rank)
    return choice,candidate
