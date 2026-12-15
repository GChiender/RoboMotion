"""Warmup vs common joint perturbations. Same scoring clocks, untouched MIT inputs."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys,copy
from pathlib import Path
import numpy as np
import mujoco as mj
from .long_capture import (MS,STEP,HERE,FILES,FRAMES,inputs,prepare,seed,arm_tape,ref,need,digest)
from .long_feedback import delayed,STRIDE
from .long_math import feedback
from .long_metrics import metric

MODES={'hip':(0,),'thigh':(1,),'calf':(2,),'hip_thigh':(0,1),
       'all3':(0,1,2),'damping':(0,1,2),'stiffness':(0,1,2),'short':(0,1,2)}
PRE=(0,120,500,1000)

def align(t,b,ms):
    if ms<0 or np.any(np.diff(t)<=0):raise ValueError('history')
    i=int(t.searchsorted(int(b)-ms*MS))
    if not 24<=i<len(t) or t[i]>b:raise ValueError('support')
    n=int((b-t[i])//STEP)
    if not 0<=b-n*STEP-t[i]<STEP:raise ValueError('alignment')
    return i,n

def mean_torque(q,v,q0,K,D,mode,k):
    if mode not in MODES:raise ValueError('branch')
    x=np.zeros(16)
    if mode=='short' and k>=960:return x
    dp=(q[:12]-q0[:12]).reshape(3,4).mean(1)
    dv=v[:12].reshape(3,4).mean(1)
    offset=-(K*(mode!='damping'))*dp-(D*(mode!='stiffness'))*dv
    for j in MODES[mode]:x[4*j:4*j+4]=max(-K/2,min(K/2,offset[j]))
    return x

def simulate(w,ids,start,tape,mode):
    d=copy.copy(start)
    m=w.model
    n=len(tape)
    x=np.empty((n,42))
    tau=np.empty((n,16))
    extra=np.zeros_like(tau)
    cap=np.minimum(tape[:,:,5],w.limit)
    contact=np.zeros(n,dtype=bool)
    wheels=set(ids)
    part=''
    mass=m.body_mass.sum()
    h=float(d.subtree_com[1,2])
    K=mass*np.linalg.norm(m.opt.gravity)*h/4.
    D=1.4*np.sqrt(K*mass*h*h/4.)
    q0=d.qpos[w.qi].copy()
    for k,u in enumerate(tape):
        q=d.qpos[w.qi]
        v=d.qvel[w.vi]
        x[k,:7]=d.qpos[:7]
        x[k,7:10]=d.qvel[3:6]
        x[k,10:26]=q
        x[k,26:]=v
        if mode in MODES and k%STRIDE==0:
            delayed(extra,k,mean_torque(q,v,q0,K,D,mode,k))
        p,r,ff,kp,kd,_=u.T
        base=ff+kp*(p-q)+kd*(r-v)
        tau[k]=feedback(base,extra[k],kd,cap[k]) if mode in MODES else np.clip(base,-cap[k],cap[k])
        d.ctrl[w.ai]=tau[k]
        mj.mj_step(m,d)
        for c in d.contact:
            if c.efc_address<0 or c.dist>=0 or 0 not in c.geom:continue
            ident=max(c.geom)
            if ident not in wheels:
                contact[k]=True
                if not part:part=m.geom(ident).name
    need(np.isfinite(x).all() and np.isfinite(tau).all() and not any(z.number for z in d.warning)
         and abs(d.time-start.time-n*.0005)<1.e-8 and not (abs(tau)>cap).any(),'simulation')
    receipt=dict(kp=K,kd=D,first_geom=part,request_rms=ref.rms(extra[:,:12]),
                 request_peak=abs(extra).max(),cap_hits=int((abs(tau)>=cap).sum()))
    return x,tau,contact,receipt

def branch(job):
    key,frame,variant=job
    w,ids=robot
    config=models[frame]
    stream,info,*_=sources[key]
    old=previous[key,frame]
    jt,j,it,imu,tx,u=stream
    b=int(old['seed_ns'])
    nominal=int(variant) if variant not in MODES else 0
    mode=('warm'+str(nominal) if nominal else 'off') if variant not in MODES else variant
    i,n=align(it,b,nominal)
    a=b-n*STEP
    grid=a+np.arange(n+2*int(old['span_ms']))*STEP
    need(grid[n]==b and it[i]<=a and a-it[i]<STEP,'warm start')
    hist=slice(i-24,i+1)
    use=slice(jt.searchsorted(it[i-24],'right')-1,jt.searchsorted(it[i],'right'))
    d,h,_=seed(w,ids,config,it[hist],imu[hist],jt[use],j[use])
    tape=arm_tape('record',a,grid,tx,u,None,None)
    need(digest(grid[n:],tape[n:])==old['tape'],'seed grid')
    if n==0:need(h==old['history'],'prefix')
    x,tau,c,receipt=simulate(w,ids,d,tape,mode)
    if mode=='off':need(digest(x,tau)==old['trace'],'baseline')
    y=config[2].restore(x)
    v=(y[n,:3]-y[n-1,:3])/.0005 if n else config[1].T@d.qvel[:3]
    tag=dict(clip=key,frame=frame,mode=mode,seed_ns=b)
    scores,_,_,out=metric(tag,grid[n:],y[n:],stream,v,c[n:])
    summary=dict(**tag,status=info['status'],reason=info['reason'],seed_imu_ns=int(it[i]),
          start_ns=a,history=h,tape=old['tape'],full_tape=digest(grid,tape),trace=digest(x,tau),
          observed=digest(y),contact_ms=(np.argmax(c)-n)*.5 if c.any() else None,
          contact_samples=int(c.sum()),contact_pre=int(c[:n].sum()),min_height=x[:,2].min(),
          **receipt,**out)
    print(key,frame,mode,'tilt',round(scores[-1]['tilt'],3),'yaw',round(scores[-1]['yaw'],3),
          'first_ground',summary['contact_ms'],flush=True)
    return summary,scores

def run(dest,n):
    global robot,models,sources,previous
    need(dest.parent==HERE and dest.exists() and 1<=n<=6,'scope')
    robot,models,sources,previous,_=inputs()
    tasks=[(k,f,v) for f in ('mix','gap120') for v in (*PRE,*MODES) for k in FILES]
    with ProcessPoolExecutor(n,mp_context=get_context('fork')) as pool:
        result=list(pool.map(branch,tasks))
    ref.dump(dest/'预跑与关节.csv',[r for r,_ in result])
    ref.dump(dest/'补查各轴.csv',[r for _,scores in result for r in scores])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
