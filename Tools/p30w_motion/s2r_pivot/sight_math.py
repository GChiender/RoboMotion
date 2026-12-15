"""All clocks in relative time. No inertial signal enters a fit or endpoint allocation."""
import numpy as np
from scipy.spatial.transform import Rotation as R

def window(t,a,b):
    t=np.asarray(t)
    if (t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or
            not (t[0]<=a<b<=t[-1]) or np.any(np.diff(t)<=0)):
        raise ValueError('coverage')
    overlap=np.maximum(0,np.minimum(t[1:],b)-np.maximum(t[:-1],a))
    return overlap/np.diff(t)

def edges(t,a,b,method):
    w=window(t,a,b)
    if method=='chain':return [(i,i+1,float(w[i])) for i in np.flatnonzero(w>0)]
    if method!='endpoints':raise ValueError('method')
    def locations(at):
        j=int(np.searchsorted(t,at))
        if t[j]==at:return [(j,1.)]
        right=float(at-t[j-1])/(t[j]-t[j-1])
        return [(j-1,1.-right),(j,right)]
    return [(i,j,x*y) for i,x in locations(a) for j,y in locations(b)]

def aggregate(vectors,method):
    if method=='endpoints':return sum(z*u for z,u in vectors)
    if method!='chain':raise ValueError('method')
    value=R.identity()
    for z,u in vectors:value=value*R.from_rotvec(z*u)
    return value.as_rotvec()

def orientations(t,xyzw,query,limit):
    from scipy.spatial.transform import Slerp
    idx=np.searchsorted(t,query)
    if (min(idx)<1 or max(idx)>=len(t) or
            not np.all((np.diff(t)>0)&(np.diff(t)<=limit)) or
            not np.all(abs(np.linalg.norm(xyzw,axis=1)-1)<.02)):
        raise ValueError('reference')
    return Slerp((t-t[0])*1e-9,R.from_quat(xyzw))((query-t[0])*1e-9)

def attitude_diff(rot,i,j):
    return (rot[i].inv()*rot[j]).as_rotvec()

def yaw(rot):
    return np.unwrap(rot.as_euler('ZYX')[:,0])

def interior(t,a,b,links):
    return [(i,j,1.) for i,j,w in links if t[i]>=a and t[j]<=b]
