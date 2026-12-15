"""Past 5 IMU observations and 16-axis drive samples only. SI, board ns."""
import numpy as np
import mujoco as mj
from s2r_coast.load_contact import points,jac
from s2r_coast.load_math import drive
from s2r_isolation.state_run import initialize
from .motion import invert,speed,window,check,MS

ARMS=('base','dynamic','static','equal','lowest','reverse','effort')
LOADS=('dynamic','static','effort')
LEGS=('FL','FR','RL','RR')
def solve(w,ids,t,z,u,zt,level):
    """Estimate using a single segment. level[:, :,:3] carries q, dq and effort."""
    m=w.model
    check(np.array_equal(ids,[m.geom(k+"_foot_0").id for k in LEGS]),"wheel order")
    check(t.shape==zt.shape==(5,) and t.dtype==zt.dtype==np.int64 and
          np.all(np.diff(t)>0) and np.all(np.diff(zt)>0) and
          np.all((0<=t-zt)&(t-zt<=4*MS)) and z.shape==(5,10) and u.shape==(5,16)
          and level.shape==(5,16,3) and all(np.isfinite(x).all() for x in (z,u,level)),'history')
    check(m.nv==22 and m.opt.cone==1 and m.geom_condim[0]==3 and not m.npair and
          np.all(m.geom_priority[ids]==m.geom_priority[0]) and
          np.all(np.maximum(m.geom_friction[ids,0],m.geom_friction[0,0])==.7)
          and np.all(m.geom_size[ids,0]==.108),'friction law')
    jacobian=np.empty((5,4,3,22))
    v=np.empty((5,4))
    gap=np.empty((5,4))
    acc=np.empty((5,3))
    M=np.empty((5,22,22))
    moving=np.empty((5,22))
    static=np.empty_like(moving)
    for k in range(5):
        d,_=initialize(w,ids,z[k],level[k,:,0],level[k,:,1],0)
        # Qacc for a world-translating free joint is world linear, local angular.
        acc[k]=d.xmat[1].reshape(3,3)@z[k,:3]+m.opt.gravity
        bottom=points(m,d,ids)[1]
        gap[k]=bottom[:,2]
        J=jac(m,d,ids,bottom)
        v[k]=J[:,2]@d.qvel
        jacobian[k]=J
        mj.mj_fullM(m,M[k],d.qM)
        moving[k]=d.qfrc_bias-d.qfrc_passive+m.dof_frictionloss*np.sign(d.qvel)
        d.qvel[:]=0.
        mj.mj_forward(m,d)
        static[k]=d.qfrc_bias-d.qfrc_passive
    dt=np.diff(t)*1.e-9
    span=dt.sum()
    a=np.empty((4,22))
    a[:,:3]=.5*(acc[1:]+acc[:-1])
    a[:,3:6]=np.diff(z[:,3:6],axis=0)/dt[:,None]
    a[:,w.vi]=np.diff(level[:,:,1],axis=0)/(1.e-9*np.diff(zt)[:,None])
    # Trapezoids for state and velocity-independent terms. Integrate the
    # secant acceleration against the interval mean of M(q).
    alpha=(np.r_[dt,0.]+np.r_[0.,dt])/(2*span)
    A=np.tensordot(alpha,jacobian,axes=(0,0))
    dyn=alpha@moving+dt@np.einsum('ijk,ik->ij',.5*(M[1:]+M[:-1]),a)/span
    pd=alpha@u
    raw=alpha@level[:,:,2]
    q=np.full((5,4),1.)
    low=q*(gap==gap.min(axis=1,keepdims=True))
    vz=dict(base=0.,equal=speed(t,acc[:,2],v,q),lowest=speed(t,acc[:,2],v,low))
    evidence={}
    for method in LOADS:
        b=(alpha@static) if method=='static' else dyn.copy()
        b[w.vi]-=raw if method=='effort' else pd
        f=invert(A,b,.7)
        res=A.reshape(12,22).T@f.ravel()-b
        weight=f[:,2]
        check(weight.sum()>1.e-8,'no loaded contact')
        vz[method]=speed(t,acc[:,2],v,q*weight)
        evidence[method]=dict(normal=weight,base_z=b[2],delta_z=res[2],
                 torque_rms=float(np.sqrt(np.mean(res[w.vi]**2))),torque_peak=float(max(abs(res[w.vi]))),
                 force_error=float(np.linalg.norm(res[:3])),moment_error=float(np.linalg.norm(res[3:6])),
                 loaded_gap_mm=float(1000*weight@np.mean(gap,axis=0)/weight.sum()))
    vz['reverse']=-vz['dynamic']
    meta=dict(rms_raw=float(np.sqrt(np.mean((raw-pd)**2))),az=float(alpha@acc[:,2]),
              vz=vz,loads=evidence,dz=v,gap=gap,acceleration=acc[:,2])
    return meta

def observe(w,ids,it,imu,jt,j,mt,mit,seed,delay):
    ii,jj,kk=window(it,jt,mt,seed,delay)
    state=j[jj,:,:3].copy()
    ctrl=mit[kk,np.arange(16),:6]
    check(np.all(np.isfinite(ctrl)) and np.all(j[jj,:,6]==0),'invalid motor history')
    tau=drive(ctrl,state[:,:,0],state[:,:,1],w.limit)
    ans=solve(w,ids,it[ii],imu[ii],tau,jt[jj],state)
    return ans,ii,jj,kk

def history_rows(tag,x,t,st,ct):
    rows=[]
    for i in range(5):
        for k,kleg in enumerate(LEGS):
            rows.append(dict(**tag,n=i,axis=kleg,stamp=t[i],joint=st[i],latest=ct[i].max(),
                az=x['acceleration'][i],gap_mm=1000*x['gap'][i,k],contact_vz=x['dz'][i,k]))
    return rows

def estimates(tag,x):
    return [dict(**tag,arm=m,vz=x['vz'][m],rms_raw=x['rms_raw'],az=x['az'],
                 **dict(zip(LEGS,d['normal'])),**{n:v for n,v in d.items() if n!='normal'})
           for m,d in x['loads'].items()]
