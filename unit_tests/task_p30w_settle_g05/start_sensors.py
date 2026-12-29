"""Compare accepted reference and actual delayed direction at the same 100 ms pause."""
from measure import ROOT,warm,tl
from converge import Converge
from core_v03.odometry import rolling
from core_v03.controller import FORE,SIDE,Q_STAND
from reverse import yaw_rate
from concurrent.futures import ProcessPoolExecutor
def one(n):
    w=warm(.9,[-1.3]*n+[0.]*5,Converge)
    v=rolling(w.gyro,w.down,w.q_sample,w.dq_sample)
    u=w.controller
    return dict(n=n,phase=u.phase,angle=u.angle,age=u.age,accepted=u.velocity[2],gyro=w.gyro[2],heading=yaw_rate(w.gyro,w.down),
           blend=u.blend,scale=u.scale,wx=w.gyro[0],wy=w.gyro[1],roll=-w.down[1],pitch=w.down[0],hip=FORE@(w.q_sample[:4]-Q_STAND[:4])/4,side=SIDE@(w.q_sample[:4]-Q_STAND[:4])/4,vx=v[0],vy=v[1],drift=u.drift[0],side_drift=u.drift[1])
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:tl.table(ROOT/'reentry_speed.csv',list(pool.map(one,range(150,174))))
