"""Trace equilibrium and torque under the same frozen integrator."""
from diagnose import Tap
import sys
from concurrent.futures import ProcessPoolExecutor
from measure import ROOT,rows,tl,angle,sim,Plan,Profile
import numpy as np
from core_v01.controller import FORE,REF,SIDE

def job(args):
    key,out=args
    original=sim.Recorder
    sim.Recorder=Tap
    try:
        r=angle(key)
        w=Tap.current
        d=w.finish()
        names=w.w.names
    finally:
        sim.Recorder=original
        Tap.current=None
    off=round((r['first_s']+r['active_s'])/.02)+1
    j=np.flatnonzero(d['clips'].sum(axis=1))
    ident='_'.join(map(str,key))
    save=[]
    y=np.degrees(np.unwrap(d['yaw']))
    for t in sorted(set(range(off-10,off+22))|set(np.flatnonzero(d['clips'].sum(axis=1)))):
        u=d['mit'][t]
        joint=d['joint'][t]
        kp,kd,cap=u[:,3:].T
        torque=kp*(u[:,0]-joint[:16])+kd*(u[:,1]-joint[16:32])+u[:,2]
        save.append(dict(key=ident,tick=t,t=t-off,phase=d['meta'][t,0],raw=d['request'][t],accepted=d['accepted'][t],blend=d['meta'][t,3],
            yaw=y[t]-y[off],wz=d['gyro'][t,2],wx=d['gyro'][t,0],wy=d['gyro'][t,1],
            hip_q=FORE@(joint[:4]-REF)/4,hip_ref=FORE@(u[:4,0]-REF)/4,
            yaw_wheel=-SIDE@u[12:,1]/4,peak_wheel=abs(u[12:,1]).max(),
            vmax=abs(joint[28:32]).max(),peak_leg_torque=abs(torque[:12]).max(),peak_wheel_torque=abs(torque[12:]).max(),
            hit=' '.join(np.array(names)[d['clips'][t]>0]),count=d['clips'][t].sum()))
    tl.table(out/(ident+'.csv'),save)
    return dict(**r,hit=' '.join(np.array(names)[d['clips'].sum(axis=0)>0]),first=int(j[0])-off if j.size else None,last=int(j[-1])-off if j.size else None)

if __name__=='__main__':
    out=ROOT/sys.argv[2];out.mkdir(parents=True)
    rs=rows(ROOT/sys.argv[1]/'scores.csv')
    keys=[(r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m']))for r in rs if int(r['clips']) or abs(float(r['error']))>2]
    with ProcessPoolExecutor(12) as p: data=list(p.map(job,[(k,out)for k in keys]))
    tl.table(out/'limiting.csv',data)
    for r in data[:7]:print(r['hit'],r['first'],r['last'])
