from fixed_cases import rows
from pathlib import Path
from focus import ROOT
import sys
import numpy as np

def key(r):
    return r['shape'],float(r['mu']),int(r['pause'])
old={key(r):r for r in rows(ROOT/'verified/seam.csv')}
new={key(r):r for r in rows(Path(sys.argv[1]))}
assert set(old)==set(new) and len(old)==270
for mu in (.5,.7,.9,None):
    keys=[k for k in sorted(old) if mu is None or mu==k[1]]
    print('mu',mu,len(keys))
    for a,b in [('stopped','good'),('clips','clips'),('wheel_limit','touch'),('pre','pre'),('error','error'),('peak_xy_m','xy')]:
        u,v=[np.array([abs(float(r[k][z])) for k in keys]) for r,z in [(old,a),(new,b)]]
        print(a,"sum",u.sum(),v.sum(),"max",u.max(),v.max(),"lower/equal/higher",(v<u).sum(),(v==u).sum(),(v>u).sum())
