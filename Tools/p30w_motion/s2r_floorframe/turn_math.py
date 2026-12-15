"""Sensor → body → sloped simulation coordinates; arrays of IMU quaternions use xyzw."""
import numpy as np
import mujoco as mj
from s2r_rgb.contact_static import fit_rot
from s2r_contactbias.level import compose
from s2r_wheelphase.fusion import increment as flat_increment

MS=1_000_000
G=np.array([0.,0.,-9.81])
OFFSETS=(0,150,300,450)
ARMS=('gap120','half','body','world','mix','b','w','smooth','flatG')

def frames(params):
    z=np.asarray(params,dtype=float)
    if z.shape!=(4,) or not np.isfinite(z).all() or max(abs(z))>.05:raise ValueError('static prior')
    def basis(v):
        n=np.r_[v,np.sqrt(1-v@v)]
        return fit_rot(np.eye(3)[2],n)[0]
    return basis(z[:2]),basis(z[2:]).T

def quaternion(R):
    if (R.shape!=(3,3) or not np.isfinite(R).all() or
            np.max(abs(R@R.T-np.eye(3)))>1.e-11 or np.linalg.det(R)<=0):
        raise ValueError('invalid rotation')
    q=np.empty(4)
    mj.mju_mat2Quat(q,np.ascontiguousarray(R).ravel())
    return q[[1,2,3,0]]

def orientation(q,B,W):
    if (not np.isfinite(q).all() or np.max(abs(np.linalg.norm(q,axis=1)-1))>.02):
        raise ValueError('invalid quaternion')
    # (W R B')' = B R' W'. Keep the original IMU quaternion norm and sign.
    if np.array_equal(B,np.eye(3)) and np.array_equal(W,np.eye(3)):return q.copy()
    conj=np.array([-1.,-1.,-1.,1.])
    r=compose(q,quaternion(B.T))
    return compose(conj*r,quaternion(W.T))*conj

def convert(im,B,W):
    out=im.copy()
    out[:,6:10]=orientation(im[:,6:10],B,W)
    out[:,:3]=im[:,:3]@B.T
    out[:,3:6]=im[:,3:6]@B.T
    return out

def recover(x,B,W):
    out=x.copy()
    out[:,[4,5,6,3]]=orientation(x[:,[4,5,6,3]],B.T,W.T)
    out[:,7:10]=x[:,7:10]@B
    out[:,:3]=x[:,:3]@W
    return out

def increment(t,im,gravity):
    """Integrate to the last sample. Gravity is constant in each world frame."""
    raw=flat_increment(t,im)
    if np.array_equal(gravity,G):return raw
    return raw+np.outer((t[-1]-t)*1.e-9,gravity-G)

def angle(a,b):return (a-b+180.)%360.-180.

def yaw(q):
    x,y,z,w=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.degrees(np.arctan2(2.*(x*y+w*z),1.-2.*(y*y+z*z)))

def pulse(t,u,d):
    if (d not in (-1,1) or u.shape!=(len(t),3) or not np.isfinite(u).all()
           or (np.diff(t)<=0).any() or np.any(u[:,:2]) or np.any(u[:,2]*d<0)):
        raise ValueError('unexpected command')
    ix=np.where(np.diff(np.r_[False,u[:,2]!=0,False]))[0]
    if len(ix)!=2 or ix[0]==0 or ix[1]>=len(t):raise ValueError('incomplete pulse')
    return int(t[ix[0]]),int(t[ix[1]])

def audit(t,h,limit):
    if t.shape!=h.shape or t.ndim!=1 or len(t)<2 or t.dtype!=np.int64 or h.dtype!=np.int64:
        raise ValueError('clock shape')
    a,b=np.diff(t),np.diff(h)
    if a.min()<=0 or b.min()<0 or a.max()>limit*MS or b.max()>20*MS:raise ValueError('clock gap')
    return dict(n=len(t),board_ms=a.max()/MS,host_ms=b.max()/MS,first_ns=int(t[0]),last_ns=int(t[-1]))

def available(t,a,b):
    if b<=a or np.any(np.diff(t)<=0) or t[0]>a or t[-1]<b:raise ValueError('clock range')
    nominal=range(int(a),int(b),600*MS)
    out=[]
    for n in nominal:
        i=int(t.searchsorted(n))
        if i<24:raise ValueError('past')
        if t[i]+480*MS>=b:break
        out.append(i)
    if not out:raise ValueError('short segment')
    return out,len(nominal)-len(out)

def support(t,lo,hi,limit):
    if lo>hi or t[0]>lo or t[-1]<hi:raise ValueError('support')
    use=slice(int(t.searchsorted(lo,'right')-1),int(t.searchsorted(hi)+1))
    x=np.diff(t[use])
    if not len(x) or x.min()<=0 or x.max()>limit*MS:raise ValueError('support gap')
    return use
