"""Clock coverage on both sides of a cut. No host timing correction."""
import numpy as np
def yaw(a):
    if a.ndim!=2 or a.shape[1]!=4 or not np.isfinite(a).all() or np.max(abs(np.linalg.norm(a,axis=1)-1))>.02:
        raise ValueError('invalid rotation')
    x,y,z,w=a.T
    angles=np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z))
    return np.degrees(angles-angles[0])
def span(t,h,on,off,limit):
    a,b=t.searchsorted([on,off])
    if not (0<a<=b<len(t) and on<off):raise ValueError('missing support')
    u=np.diff(t[a-1:b+1]);v=np.diff(h[a-1:b+1])
    if not (0<u.min()<=u.max()<=limit*1.e6 and v.min()>=0):raise ValueError('gap')
    return u.max()/1.e6,v.max()/1.e6
