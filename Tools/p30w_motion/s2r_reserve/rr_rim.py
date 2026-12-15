"""Evaluation only. Reconstruct wheel rim geometry relative to other wheels."""
import numpy as np
from .rr_roll import mj,g,p,NEED

def kin(w,d,names):
    m=w.model
    _,gap,ids=g.contact(m,d,names)
    out=[]
    jac=np.empty((3,m.nv))
    for j in ids:
        a=d.geom_xmat[j].reshape(3,3)[:,2]
        z=np.array([0.,0.,1.])-a[2]*a
        # Midline rather than edge for longitudinal/lateral velocity.
        point=d.geom_xpos[j]-m.geom_size[j,0]*z/np.linalg.norm(z)
        mj.mj_jac(m,d,jac,None,point,m.geom_bodyid[j])
        out.append((jac@d.qvel)[:2])
    return gap-gap.min(),np.array(out)

def rim(w,names,par,t,src):
    d=mj.MjData(w.model);B,S=g.rotate(par[:2]),g.rotate(par[4:])
    rows=[]
    for item in src:
        q,v=g.mo(item[:4]/np.linalg.norm(item[:4]),item[4:7],B,S,False)
        d.qpos[3:7],d.qvel[3:6]=q,v
        d.qpos[w.qi]=item[7:23]
        d.qvel[w.vi]=item[23:39]
        mj.mj_fwdPosition(w.model,d)
        gap,xy=kin(w,d,names)
        rows.append(np.r_[gap*1000,np.linalg.norm(xy[2]-xy[3]),np.linalg.norm(xy[1]-xy[3])])
    NEED(len(rows)==len(t),'rim clock')
    return np.asarray(rows)

def reconstruct(w,z,record):
    t=record['imu_ns'];tj=record['state_ns']
    keep=(t>=tj[0])&(t<=tj[-1]);t=t[keep]
    r=record['imu'][keep]
    x=record['state']
    src=np.c_[r[:,[9,6,7,8]],r[:,3:6],g.sample(tj,np.c_[x[:,:,0],x[:,:,1]],t)]
    return t,rim(w,z['axes'],z['par'],t,src),rim(w,z['axes'],z['par']*0,t,src)

def forecast(w,z,mode,t):
    return rim(w,z['axes'],z['par'],t,g.sample(p.td,z[mode+'_dense'][:,3:42],t))
