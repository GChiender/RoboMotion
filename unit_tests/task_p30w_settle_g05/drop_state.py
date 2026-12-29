"""Inspect native controller state at transition, not simulator truth."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys
from sensed_return import Sensed
from measure import ROOT,warm,tl
from core_v03.odometry import rolling
from core_v03.controller import TURNS, MID, LOW, Q_STAND, FORE,SIDE
from pressure import coherent
from observe_lag import align

def trial(k):
    mu,n,g=k
    w=warm(mu,[-1.3]*n+[0.]*g,Sensed)
    c=w.controller
    omega=w.gyro;down=w.down;q=w.q_sample;dq=w.dq_sample
    o=omega,down,q,dq
    vx,vy=rolling(*o);x,y=rolling(*align(*o,'joint_time'))
    return dict(mu=mu,n=n,g=g,accepted=c.velocity[2],phase=c.phase,angle=c.angle,age=c.age,integral=c.integral,blend=c.blend,
        pitch=down[0],roll=-down[1],wx=omega[0],wy=omega[1],wz=omega[2],vx=vx,vy=vy,x=x,y=y,
        hip=FORE@(q[:4]-Q_STAND[:4])/4,side=SIDE@(q[:4]-Q_STAND[:4])/4,drift=c.drift[0],lateral=c.drift[1],
        keep=int(coherent(-c.velocity[2],omega)),scale=c.scale,top=max(abs(dq[12:])))
if __name__=='__main__':
    with ProcessPoolExecutor(11)as pool:tl.table(ROOT/sys.argv[1],list(pool.map(trial,[(.9,n,g)for n in (150,153,158,170,172,181,185,186,187,188)for g in (2,3,5,8,9)])))
