"""Frozen tape is the only input after initialization. No measurement argument."""
import copy
import numpy as np
import mujoco as mj
from .long_feedback import linearize,body,selected,correction,delayed,STRIDE,ARMS
from .long_math import feedback

def simulate(w,ids,start,tape,mode):
    if mode not in ARMS:raise ValueError('arm')
    d=copy.copy(start)
    model=w.model
    spec=linearize(w,ids,d)
    vertical=-model.opt.gravity/np.linalg.norm(model.opt.gravity)
    wheels={int(v) for v in ids}
    n=len(tape)
    cap=np.minimum(tape[:,:,5],w.limit)
    if (tape.shape!=(n,16,6) or not np.isfinite(tape).all() or
            not (cap>0).all() or n<1 or model.opt.timestep!=.0005):raise ValueError('tape')
    x=np.empty((n,42))
    tau=np.empty((n,16))
    original=np.empty_like(tau)
    add=np.zeros_like(tau)
    peak=np.empty((n+STRIDE-1)//STRIDE)
    contact=np.zeros(n,dtype=bool)
    parts={}
    pre=[]
    for k,cmd in enumerate(tape):
        q=d.qpos[w.qi]
        v=d.qvel[w.vi]
        x[k,:7]=d.qpos[:7]
        x[k,7:10]=d.qvel[3:6]
        x[k,10:26]=q
        x[k,26:]=v
        if k%STRIDE==0:
            j=k//STRIDE
            pre.append((body(d.qpos[3:7],vertical),d.qvel[3:6].copy()))
            if mode=='lag20' and j<2:
                y,F=np.zeros(16),np.zeros(4)
            else:
                up,omega=pre[j-2 if mode=='lag20' else j]
                y,F=correction(spec,up,omega,selected(mode,k))
            delayed(add,k,y)
            peak[j]=max(abs(F))
        p,r,ff,kp,kd,_=cmd.T
        base=ff+kp*(p-q)+kd*(r-v)
        original[k]=np.clip(base,-cap[k],cap[k])
        tau[k]=original[k] if mode=='off' else feedback(base,add[k],kd,cap[k])
        d.ctrl[w.ai]=tau[k]
        mj.mj_step(model,d)
        for c in d.contact:
            if c.efc_address<0 or c.dist>=0 or 0 not in c.geom:continue
            ident=max(c.geom)
            if ident not in wheels:
                contact[k]=True
                if ident not in parts:parts[ident]=k
    if (not np.isfinite(x).all() or not np.isfinite(tau).all() or
            any(z.number for z in d.warning) or abs(d.time-start.time-n*.0005)>1.e-8):
        raise ValueError('integration')
    extra=tau-original
    if ((abs(tau)>cap).any() or max(peak)>spec.cap+1.e-10 or
            np.max(abs(add[:,12:]))>spec.wheel_cap+1.e-10):raise ValueError('bounds')
    def rms(z):return float(np.sqrt(np.mean(z*z)))
    receipt=dict(kg=model.body_mass.sum(),height=spec.h,kp=spec.kp,kd=spec.kd,
      nominal_peak_N=peak.max(),max_delta_N=spec.cap,wheel_cap=spec.wheel_cap,
      request_speed_rms=rms(add[:,12:]),request_speed_max=abs(add[:,12:]).max(),
      delta_leg_rms=rms(extra[:,:12]),delta_wheel_rms=rms(extra[:,12:]),
      delta_peak=abs(extra).max(),cap_hits=int((abs(tau)>=cap).sum()),
      min_height=x[:,2].min(),contact_ms=min(parts.values())*.5 if parts else None,
      first_geom=model.geom(min(parts,key=parts.get)).name if parts else '',
      geom_list='|'.join(sorted(model.geom(z).name for z in parts)),contact_samples=int(contact.sum()))
    return x,tau,add,contact,receipt
