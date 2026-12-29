"""Measure spring recoil relative to last causal (one sample old) terminal input."""
from duration import *
from measure import tl,sim
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core_v03.controller import FORE,Q_STAND,TRACK,SIDE,ROLL
from reverse import yaw_rate

def replay(job):
    name,k=job
    ctrl,plan=candidate(name)
    before=sim.Recorder
    series=[]
    class Track(before):
        def tick(self,z,stand=False):
            w=self.w
            y=sim.yaw(w.data)
            q=w.q_sample;dq=w.dq_sample
            a=FORE@(q[:4]-Q_STAND[:4])/4*.447/.3015
            b=FORE@dq[:4]/4*.447/.3015
            h=FORE@(w.mit[:4,0]-Q_STAND[:4])/4*.447/.3015
            v=yaw_rate(w.gyro,w.down)
            e=ctrl().hip_forecast
            series.append(dict(yaw=y,skew=a,rate=b,estimate=a+DT*b,reference=h,wz=v,previous=e or 0.,raw=z,
                 phase=ctrl().phase,angle=ctrl().angle,omega=-SIDE@dq[12:]/(4*TRACK*ROLL),stopped=stand))
            return super().tick(z,stand)
    sim.Recorder=Track
    try:d=common(k,ctrl,plan)
    finally:sim.Recorder=before
    if d['status']!='released':return []
    off=next(i for i,p in enumerate(series)if p['stopped'])
    y=np.degrees(np.unwrap([p['yaw']for p in series]))
    end=np.median(y[-25:])
    actual=d['tail_deg']
    assert abs(end-y[off]-actual)<1.e-8
    out=[]
    for t in range(-6,15):
        u=series[off+t]
        out.append(dict(variant=name,style=k[0],mu=k[1],r=k[2],n=k[3],m=k[-1],gap=k[4]if len(k)==6 else 1,t=t,error=d['error'],rebound=actual,dist_to_final=end-y[off+t],to_target=end-y[off+t]-d['error'],**u))
    return out

if __name__=='__main__':
    keys=dev()
    names=sys.argv[2:] or ['none_8_low','both_8_low']
    with ProcessPoolExecutor(6)as pool:
        rr=[x for es in pool.map(replay,[(name,k)for k in keys for name in names])for x in es]
    tl.table(ROOT/sys.argv[1],rr)
    for name in names:
        for i in (-3,-2,-1,0,1,2,5,10):
            part=[r for r in rr if r['variant']==name and r['t']==i]
            y=np.array([r['dist_to_final'] for r in part])
            x=np.array([[r[k] for k in ('skew','estimate','reference','previous','wz','raw','omega')]for r in part])
            print(name,i,len(y),np.round(np.corrcoef(np.column_stack((y,x)).T)[0,1:],3))
