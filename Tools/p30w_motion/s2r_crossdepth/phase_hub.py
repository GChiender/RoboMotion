"""Differential rolling kinematics only. Never feedback into the simulation."""
import numpy as np
import mujoco as mj
from s2r_newaisle.grip_run import require,real,STEP,MS,sample
from s2r_newaisle.grip import WHEELS
from .phase import shape,center,travel

def rotations(q):
    n=np.linalg.norm(q,axis=1)
    require(np.isfinite(q).all() and (np.abs(n-1)<.05).all(),'invalid quaternion')
    rot=np.empty((len(q),9))
    for angle,matrix in zip(q/n[:,None],rot):mj.mju_quat2Mat(matrix,angle)
    return rot.reshape(-1,3,3)

def interpolate(stamps,q,t):
    require(stamps[0]<=t[0] and stamps[-1]>=t[-1] and (np.diff(stamps)>0).all(),'outside IMU')
    right=np.maximum(stamps.searchsorted(t),1)
    l=right-1
    fraction=(t-stamps[l])/(stamps[right]-stamps[l])
    b=q[right].copy()
    b[(q[l]*b).sum(axis=1)<0]*=-1
    return rotations(q[l]+(b-q[l])*fraction[:,None])

def proxy(t,q,dq,rot):
    if q.shape!=(len(t),12) or rot.shape!=(len(t),3,3):raise ValueError('FK arrays')
    xyz=shape(q)
    fx=rot[0,:,0].copy()
    fx[2]=0
    fx/=np.linalg.norm(fx)
    fy=np.cross([0.,0.,1.],fx)
    joint=np.einsum('tij,i->tj',rot,fy)
    hip=q[:,:4]
    axle=joint[:,1:2]*np.cos(hip)+joint[:,2:3]*np.sin(hip)
    rx=joint[:,:1]
    # Common translation and angular rate cancel after subtracting mean of the four wheels.
    x=np.einsum('tij,tkj,i->tk',rot,xyz,fx)
    increments=np.diff(q,axis=0)
    dh,dt,dc=np.hsplit(increments,3)
    roll=(rx[1:]+rx[:-1])*.5*dh + (axle[1:]+axle[:-1])*.5*(dt+dc)
    c=np.vstack((np.zeros((1,4)),np.cumsum(roll,axis=0)))
    wheel=108.*center(travel(t,dq*axle))
    carrier=108.*center(c)
    hub=1000.*center(x-x[0])
    demand=hub-carrier
    p=1000.*(xyz[:,:,0]-xyz[0,:,0])
    # Shapley decomposition of body longitudinal motion, not joint velocity.
    thigh=q.copy()
    thigh[:,8:]=q[0,8:]
    calf=q.copy()
    calf[:,4:8]=q[0,4:8]
    c_x=.5*(p+1000.*(shape(calf)[:,:,0]-shape(thigh)[:,:,0]))
    return dict(leg=p,calf=c_x,thigh=p-c_x,hub=hub,carrier=carrier,demand=demand,
                wheel=wheel,residual=demand-wheel)

def geometry(clip,peak,r,index,grid,history,on,cutoff,offset):
    t=r['send_ns']
    ix=(t>=on)&(t<=cutoff)
    t=t[ix]
    x=sample(grid,history,t,STEP)
    ticks=r['raw_imu_send_ns']
    l=ticks.searchsorted(t[0],'right')-1
    h=ticks.searchsorted(t[-1])+1
    require(l>=0 and h<=len(ticks) and np.max(np.diff(ticks[l:h]))<=10*MS,'IMU coverage')
    q=r['q'][ix][:,index[:12]]
    dq=r['dq'][ix][:,index[-4:]]
    obs=interpolate(ticks[l:h],r['raw_imu'][l:h][:,[9,6,7,8]],t)
    simrot=rotations(x[:,3:7])
    predicted=proxy(t,x[:,10:22]-offset,x[:,38:42],simrot)
    board=proxy(t,q-offset,dq,obs)
    other=proxy(t,q,dq,obs)
    stats=[]
    for j,axis in enumerate(WHEELS):
        s=dict(clip=clip,arm=peak,axis=axis,samples=int(len(t)),first_ns=int(t[0]),last_ns=int(t[-1]))
        for k,truth in board.items():
            pred=predicted[k]
            s[k+'_real']=real.rms(truth[:,j])
            s[k+'_sim']=real.rms(pred[:,j])
            s[k+'_error']=real.rms((pred-truth)[:,j])
        s.update(nominal=real.rms(other['residual'][:,j]),nominal_diff=real.rms((other['residual']-board['residual'])[:,j]))
        stats.append(s)
    return stats
