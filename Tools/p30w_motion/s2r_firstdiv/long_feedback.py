"""Linearized virtual load experiment. Operates on a single MuJoCo pose only."""
from dataclasses import dataclass
import numpy as np
from s2r_coast.load_contact import points,jac

ARMS=('off','legs','pitch','roll','angle','rate','wheel','joint',
      'first480','first2s','after2s','lag20')
STRIDE=20  # simulator steps at 0.5 ms each
HIP=8

@dataclass(frozen=True)
class Support:
    M:np.ndarray
    J:np.ndarray
    u:np.ndarray
    kp:float
    kd:float
    cap:float
    scale:float
    h:float
    r:float
    wheel_cap:float

def body(q,vertical):
    """Rᵀ vertical, q=wxyz. No future sensor stream is accessible here."""
    v=-q[1:]
    return vertical+2.*np.cross(v,q[0]*vertical+np.cross(v,vertical))

def linearize(w,ids,d):
    m=w.model
    _,edge=points(m,d,ids)
    J=jac(m,d,ids,edge)[:,2,w.vi[:12]]
    force_map=np.cross(edge-d.qpos[:3],[0.,0.,1.])
    R=np.column_stack([body(d.qpos[3:7],e) for e in np.eye(3)])
    A=np.vstack((np.ones(4),(R@force_map.T)[:2]))
    M=np.linalg.pinv(A)[:,1:]
    np.testing.assert_allclose(A@M,np.eye(3)[:,1:],rtol=0,atol=1.e-12)
    r=float(m.geom_size[ids[0],0])
    np.testing.assert_allclose(m.geom_size[ids,0],r)
    mass=m.body_mass.sum()
    g=np.linalg.norm(m.opt.gravity)
    u=body(d.qpos[3:7],-m.opt.gravity/g)
    h=float(d.subtree_com[1,2])
    if not .3<h<.8 or r!=.108 or not np.isfinite(J).all():raise ValueError('geometry')
    kp=2*mass*g*h
    kd=1.4*np.sqrt(kp*mass*h*h)
    scale=np.sqrt(g*h)
    return Support(M,J,u,kp,kd,mass*g/8.,scale,h,r,scale*np.sin(np.radians(3.))/r)

def allocate(M,torque,cap):
    F=M@torque
    return F*(cap/max(cap,np.max(np.abs(F))))

def selected(mode,k):
    if mode not in ARMS:raise ValueError('unknown experiment')
    if mode=='first480':return 'joint' if k<960 else 'off'
    if mode=='first2s':return 'joint' if k<4000 else 'off'
    if mode=='after2s':return 'joint' if k>=4000 else 'off'
    if mode=='lag20':return 'joint'
    return mode

def correction(spec,up,omega,mode):
    """Leg torques and wheel *velocity* increments, with separate physical units."""
    if mode not in ARMS[:8]:raise ValueError('bad arm')
    y=np.zeros(16)
    forces=np.zeros(4)
    if mode=='off':return y,forces
    angles=np.cross(up,spec.u)[:2]
    rates=(omega-(omega@up)*up)[:2]
    if mode!='wheel':
        torque=np.zeros(2)
        if mode!='rate':torque-=spec.kp*angles
        if mode!='angle':torque-=spec.kd*rates
        if mode=='pitch':torque[0]=0.
        if mode=='roll':torque[1]=0.
        forces=allocate(spec.M,torque,spec.cap)
        y[:12]=-spec.J.T@forces
    if mode in ('wheel','joint'):
        speed=(spec.scale*angles[1]+spec.h*rates[1])/spec.r
        y[12:]=min(spec.wheel_cap,max(-spec.wheel_cap,speed))
    return y,forces

def delayed(dest,k,y):
    """Zero order hold in simulated time. Truncate only at the end of this rollout."""
    dest[k+HIP:k+HIP+STRIDE,:4]=y[:4]
    dest[k:k+STRIDE,4:]=y[4:]
