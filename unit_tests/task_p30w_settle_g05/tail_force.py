"""Measured simulated contact and leg deflection after release, no controller input."""
from time_band import ROOT,tl,sim,setup,angle
from concurrent.futures import ProcessPoolExecutor
from hold_guard import Guard
from core_v01.controller import REF,SIDE,FORE
import numpy as np, sys,mujoco as mj

def record(job):
    path,k,cls,nticks=job
    info={}
    summaries=[]
    with setup(info,None,nticks):
        base=sim.Recorder
        class Observe(base):
            def tick(self,z,stand=False):
                w=self.w
                super().tick(z,stand)
                if not stand:return
                step=len(summaries)
                d=w.data;m=w.model
                q=d.qpos[w.qi];dq=d.qvel[w.vi]
                a=w.mit
                rel=q[:4]-REF
                xy=d.qpos[:2]
                s=dict(t=step*.02,yaw=sim.yaw(d),x=xy[0],y=xy[1],wz=d.qvel[5],gyro=self.data[-1][5][2],target_wheel=-SIDE@a[12:,1]/4,measured_wheel=-SIDE@dq[12:]/4,
                       hip_deflection=FORE@rel/4,hip_error=FORE@(q[:4]-a[:4,0])/4,hip_gain=a[0,3],hip_velocity=FORE@dq[:4]/4,max_dq=max(abs(dq[:12])),
                       contact=0,slip_long=0.,slip_lat=0.,slip_yaw=0.,fric_yaw=0.,load=0.,work=0.)
                for j,c in enumerate(d.contact):
                    if c.efc_address<0:continue
                    i,l=c.geom
                    ix=l if i==self.floor else i
                    mat=c.frame.reshape(3,3)
                    jac=np.zeros((3,m.nv))
                    mj.mj_jac(m,d,jac,None,c.pos,m.geom_bodyid[ix])
                    v=jac @ d.qvel
                    f=np.zeros(6);mj.mj_contactForce(m,d,j,f)
                    f=mat.T@f[:3]*(1 if i==self.floor else -1)
                    tangent=c.pos[:2]-xy
                    spin=np.array([-tangent[1],tangent[0]])
                    R=d.xmat[m.geom_bodyid[ix]].reshape(3,3)
                    axis=d.xaxis[m.body_jntadr[m.geom_bodyid[ix]]][:2].copy()
                    axis/=max(1e-8,np.linalg.norm(axis))
                    s['slip_lat']=max(s['slip_lat'],abs(axis@v[:2]))
                    s['slip_long']=max(s['slip_long'],abs(axis[1]*v[0]-axis[0]*v[1]))
                    s['slip_yaw']+=spin@v[:2]/(spin@spin)
                    s['fric_yaw']+=spin@f[:2]
                    s['work']+=f[:2]@v[:2]
                    s['contact']+=1;s['load']+=f[2]
                s['slip_yaw']/=max(1,s['contact'])
                summaries.append(s)
        sim.Recorder=Observe
        r=angle(k,cls)
    y=np.degrees(np.unwrap([s['yaw'] for s in summaries]))
    for v,s in zip(y,summaries,strict=True):s['travel_deg']=v-y[0]
    name='_'.join(map(str,(cls.__name__,*k)))
    tl.table(path/(name+'.csv'),summaries)
    return dict(key=name,error=r['error'],tail=r['tail_deg'],drift_1p5_to_10_deg=np.median(y[-25:])-np.median(y[50:75]),drift_4_to_10_deg=np.median(y[-25:])-np.median(y[175:200]))

if __name__=='__main__':
    path=ROOT/sys.argv[1];path.mkdir()
    keys=[('angle',.9,1.3,n,m)for n,m in ((167,233),(141,233),(150,175),(150,50))]+[('both',.9,1.3,141,233),('angle',.5,1.3,167,233),('angle',.9,-1.3,167,233)]
    with ProcessPoolExecutor(6)as pool:
        rr=list(pool.map(record,[(path,k,Guard,500)for k in keys]))
    tl.table(path/'summary.csv',rr)
