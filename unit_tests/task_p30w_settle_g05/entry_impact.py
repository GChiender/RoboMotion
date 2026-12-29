"""Causal measurements available on the control tick of a direct restart."""
from measure import warm,ROOT,tl
from pressure import RawTurn, H, DT
from core_v03.controller import Q_STAND
from core_v03.odometry import rolling
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
def run(job):
    n,mu=job
    w=warm(mu,[-1.3]*n,RawTurn)
    c=w.controller
    result=[]
    for g in range(1,46):
        w.step((0.,0.,0.),'walk')
        o=w.gyro
        v=rolling(o,w.down,w.q_sample,w.dq_sample)
        q=w.q_sample[:12]-Q_STAND[:12]
        tau=np.sqrt(H/9.81)
        result.append(dict(mu=mu,n=n,g=g,rate=c.velocity[2],quiet=c.quiet_frames,roll=-w.down[1],pitch=w.down[0],
            wx=o[0],wy=o[1],wz=o[2],omega=np.linalg.norm(o),tilt=np.linalg.norm(w.down[:2]),
            vx=v[0],vy=v[1],qdiff=abs(q).max(),dqdiff=abs(w.dq_sample[:12]).max(),wheels=abs(w.dq_sample[12:]).max(),blend=c.blend,
            post=abs(np.array([-w.down[1],w.down[0]])+tau*o[:2]).max(),gyro_pitch=np.linalg.norm(o[:2])))
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(12)as pool:
        d=[r for k in pool.map(run,product(range(150,174),(.5,.7,.9)))for r in k]
    tl.table(ROOT/sys.argv[1],d)
