"""Offline-only dynamics. Active commands at each substep follow the two pre-existing models."""
import numpy as np
import mujoco as mj
from s2r_contact.grade_transfer import Probe,mu,wall,split,require
from s2r_contact.grade import Hold


class Plant(Probe):
    def controller(self,w,kd,lag):
        self.controls=[]
        self.effort=[]
        self.phase=[]
        self.lag=lag
        self.delay=[8]*4+[0]*8+[11 if lag else 0]*4
        raw=w.actor.step
        brake=Hold(kd)
        def step(omega,down,q,v,cmd):
            target=raw(omega,down,q,v,cmd)
            output=brake.apply(cmd,target)
            self.controls.append(target.copy())
            self.phase.append(brake.armed and max(abs(u) for u in cmd)<=1.e-10)
            return output
        w.actor.step=step

    def intervals(self,w,mit):
        if self.lag:return split(mit,w.previous)
        early=mit.copy()
        early[:4]=w.previous[:4]
        return [(early,0,8),(mit,8,40)]

    def step(self,w,cmd):
        # rooms.integrate with per-wheel spatial material updates before forward dynamics.
        d,m=w.data,w.model
        require(w.period==40 and m.opt.timestep==.0005 and list(w.delay)==self.delay,'timing')
        if w.previous is None:
            w.aged=(d.qvel[3:6].copy(),w.gravity(),d.qpos[w.qi],d.qvel[w.vi])
        mit=w.actor.step(*w.aged,cmd)
        if w.previous is None:
            w.previous=mit.copy()
            w.previous[:,0]=w.actor.q0
            w.previous[:,1]=0.
        hit=None
        x=d.geom_xpos
        f=m.geom_friction
        worst=brake_peak=over=0.
        for active,a,b in self.intervals(w,mit):
            braking=self.phase[-2 if self.lag and a<11 and len(self.phase)>1 else -1]
            q,dq,ff,kp,kd,limit=active.T
            cap=np.minimum(limit,w.limit)
            for i in range(a,b):
                tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
                u=max(abs(tau[-1]),abs(tau[-2]),abs(tau[-3]),abs(tau[-4]))
                worst=max(worst,u)
                if braking:brake_peak=max(brake_peak,u)
                if u>60.:over+=1.
                d.ctrl[w.ai]=np.clip(tau,-cap,cap)
                if self.band:
                    for k in self.ids:
                        f[k,0]=mu(x[k,0])
                if i==39:
                    zone_x=x[self.ids,0]
                mj.mj_step(m,d)
                if d.ncon:
                    ids=d.contact.geom
                    if ((ids>0)&(ids<m.body_geomnum[0])).any():
                        hit=wall(d,m)
                        break
                if i==29: gyro,gravity=d.qvel[3:6].copy(),w.gravity()
                if i==35: pos,vel=d.qpos[w.qi],d.qvel[w.vi]
            if hit: break
        if not hit:
            w.previous=mit
            w.aged=(gyro,gravity,pos,vel)
            w.steps+=1
        require(not any(n.number for n in d.warning) and np.isfinite(d.qpos).all() and
                np.isfinite(d.qvel).all(),'integration fault')
        self.x.append(zone_x if not hit else x[self.ids,0])
        self.positions.append(x[self.ids].copy())
        self.elapsed.append(d.time)
        self.capture(w)
        self.effort.append((worst,brake_peak,over))
        return mit,hit


