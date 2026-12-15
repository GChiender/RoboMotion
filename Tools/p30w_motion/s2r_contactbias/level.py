"""Two static geometry hypotheses. Always score back in recorded sensor coordinates."""
import numpy as np
def bound(x,n):
    if x.shape!=(n,) or not np.isfinite(x).all() or (np.linalg.norm(x)>np.radians(3) if n==2 else np.max(abs(x))>.10):
        raise ValueError('correction outside prior')
def solve(height,n):
    x=np.zeros(n)
    def error(a):
        h=height(a)
        if h.shape!=(4,) or not np.isfinite(h).all():raise ValueError('wheel edge')
        return h-h.mean()
    for _ in range(5):
        h=error(x)
        A=np.column_stack([(error(x+d)-error(x-d))/2.e-5 for d in np.eye(n)*1.e-5])
        step,_,rank,_=np.linalg.lstsq(A,-h,rcond=1.e-7)
        if rank!=min(n,3):raise ValueError('rank')
        x+=step
        bound(x,n)
    return x

def quat(a):
    bound(a,2)
    r=np.linalg.norm(a)
    return np.r_[np.r_[a,0.]*.5*np.sinc(r/(2*np.pi)),np.cos(r/2)]
def rotate(v,q):
    return v+2*np.cross(q[:3],q[3]*v+np.cross(q[:3],v))
def compose(q,p):
    return np.column_stack((q[:,:3]*p[3]+q[:,3:]*p[:3]+np.cross(q[:,:3],p[:3]),q[:,3]*p[3]-q[:,:3]@p[:3]))
def transform(m,a):
    out=m.copy()
    out[:,6:10]=compose(m[:,6:10],quat(a))
    for s in (slice(3),slice(3,6)):out[:,s]=rotate(m[:,s],quat(-a))
    return out
def restore(x,a,z):
    bound(z,4)
    y=x.copy()
    y[:,[4,5,6,3]]=compose(x[:,[4,5,6,3]],quat(-a))
    y[:,7:10]=rotate(x[:,7:10],quat(a))
    y[:,18:22]-=z
    return y
