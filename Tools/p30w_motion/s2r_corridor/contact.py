"""Prospective contact hypotheses and posterior support strata, for offline replay only."""
import numpy as np
import mujoco as mj

# Wheel-floor pair: ref time, initial impedance, impedance width, impratio, IMU correction.
GRID=dict(fit1=(.005,.9,.001,100,0),wide6=(.005,.6,.006,100,0),
          soft8=(.009,.5,.008,100,0),tan10=(.005,.9,.001,10,0),
          mixed=(.005,.6,.006,10,0),mount=(.005,.9,.001,100,1),
          both=(.005,.6,.006,100,1),reverse=(.005,.9,.001,100,-1))
def phase(at,t):
    if t==-1:return -1
    if not 16000000<=t-at<=20000000:raise ValueError('phase')
    return (t-at)//500000

def near(gap,a,b):
    return (gap>.0005)&(gap<.015)&(a>=85)&(b>=85)

def mount(imu,rot):
    a=imu.copy().astype(float)
    a[3:6]=rot@imu[3:6]
    q=np.empty(4)
    mj.mju_mat2Quat(q,rot.T.flatten())
    y=np.empty(4)
    mj.mju_mulQuat(y,imu[[9,6,7,8]].astype(float),q)
    a[[9,6,7,8]]=y/np.linalg.norm(y)
    return a

def choose(stats):
    if set(stats)!={'D1','CL2','CR1'}:raise ValueError('development only')
    z=np.stack(list(stats.values()))
    if z.shape[2]!=8 or not np.isfinite(z).all() or np.min(z)<=0:raise ValueError('score')
    r=z/z[:,:1]
    cost=r[:,:,:2].mean((0,2))
    ok=((r[:,:,1]<=1.03)&(r[:,:,2:].reshape(*z.shape[:2],3,2).mean(3)<=1.05).all(2)).all(0)
    return int(np.argmin(np.where(ok,cost,np.inf))),int(cost.argmin()),cost,ok
