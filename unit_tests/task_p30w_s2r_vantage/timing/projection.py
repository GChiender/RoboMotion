"""Check whether the simulated rear-camera interpolation affected the observed label."""
from s2r_vantage.timing_check import rear_clock
from s2r_vantage.timing_review import read,controls,positions
from pathlib import Path
import sys

root=Path(sys.argv[1])
rows,ticks,cfg,hashes=read(root)
seen=diff=flips=0
for (s,k),r in rows.items():
    if not int(r['target']):continue
    values,_,_,rgb,*_=controls(root,r,hashes)
    q=values['q']
    world=positions(q,cfg['conditions'][k][s],r['branch']=='around')[-1]
    n,a,b=rear_clock(q,world,rgb)
    seen+=n
    diff+=a
    flips+=b
print(seen,diff,flips)
if (seen,diff,flips)!=(1584,0,0):raise ValueError('rear projection')
