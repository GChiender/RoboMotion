"""Virtual metrology rig. Projection is the only input boundary for physical poses."""
import numpy as np
POINTS=np.array([(x,y,.12) for x in (-.25,-.10,.10,.25) for y in (-.13,.13)])
MARK=POINTS-POINTS.mean(0)
F=1500.
B=6.
H=10.
OPT=2048.
EYE=np.asarray([[-B/2,0],[B/2,0]])

def project(center,q):
    a=np.asarray(q,dtype=float)
    if a.shape[-1]!=7 or not np.isfinite(a).all() or np.any(abs(np.linalg.norm(a[...,3:],axis=-1)-1)>1e-4):
        raise ValueError('invalid physical frame')
    v=a[...,None,4:7]
    prod=2*np.cross(v,POINTS)
    pt=a[...,None,:3]+POINTS+a[...,None,3:4]*prod+np.cross(v,prod)
    d=H-pt[...,None,:,2:3]
    if (d<=0).any():raise ValueError('behind camera')
    return OPT+(pt[...,None,:,:2]-np.asarray(center)-EYE[:,None,:])*np.array([F,-F])/d

def reconstruct(center,uv):
    """Batch triangulation. Returns positions, quality mask and shape residual."""
    u=np.asarray(uv,dtype=float)
    if u.shape[-3:]!=(2,8,2):raise ValueError('wrong correspondence count')
    ok=np.all(np.isfinite(u)&(u>=0)&(u<2*OPT),axis=(-1,-2,-3))
    left,right=u[...,0,:,:],u[...,1,:,:]
    disp=left[...,0]-right[...,0]
    ok&=np.all((disp>0)&(abs(left[...,1]-right[...,1])<=2.),axis=-1)
    safe=np.where(ok[...,None],disp,1.)
    depth=B*F/safe
    xy=np.asarray(center)+(np.where(ok[...,None,None],(left+right)/2,OPT)-OPT)*depth[...,None]/np.array([F,-F])
    pts=np.concatenate([xy,(H-depth)[...,None]],axis=-1)
    mean=pts.mean(-2)
    centered=pts-mean[...,None,:]
    a,_,b=np.linalg.svd(MARK.T@centered)
    rot=a@b
    a[...,2]*=np.where(np.linalg.det(rot)<0,-1.,1.)[...,None]
    rot=a@b
    error=np.linalg.norm(MARK@rot-centered,axis=-1).max(-1)
    pos=mean-.12*rot[...,2,:]
    ok&=(error<=.025)&(rot[...,2,2]>.85)&(pos[...,2]>-1.)&(pos[...,2]<2.)
    return pos,ok,error

def fit(center,uv):
    p,ok,_=reconstruct(center,uv)
    if np.shape(ok) or not ok:raise ValueError('unusable stereo measurement')
    return p
