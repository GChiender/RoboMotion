"""Measured sensor S to body B, original world to plane-aligned coordinates W."""
import numpy as np
from s2r_contactbias.level import quat,compose,rotate
from s2r_wheelphase.fusion import increment
G=np.array([0.,0.,-9.81])
def quaternion(v):
    v=np.asarray(v,float)
    if v.shape!=(2,) or not np.isfinite(v).all() or v@v>np.sin(np.radians(3))**2:
        raise ValueError('normal')
    x,y=v
    a=-np.arcsin(y)*.5;b=np.arctan2(x,np.sqrt(1.-v@v))*.5
    return np.array([np.cos(b)*np.sin(a),np.cos(a)*np.sin(b),-np.sin(a)*np.sin(b),np.cos(a)*np.cos(b)])
def inv(p):return p*[-1.,-1.,-1.,1.]
def left(p,q):
    return np.column_stack((q[:,:3]*p[3]+q[:,3:]*p[:3]+np.cross(p[:3],q[:,:3]),q[:,3]*p[3]-q[:,:3]@p[:3]))
class Frame:
    def __init__(self,b,w,*,angle=None,flat=False):
        self.body=quaternion(b) if angle is None else inv(quat(angle))
        self.world=inv(quaternion(w))
        self.g=G.copy() if flat else rotate(G,self.world)
    def sensor(self,m):
        out=m.copy()
        out[:,6:10]=left(self.world,compose(m[:,6:10],inv(self.body)))
        for k in (slice(0,3),slice(3,6)):out[:,k]=rotate(m[:,k],self.body)
        return out
    def restore(self,x):
        y=x.copy()
        y[:,:3]=rotate(x[:,:3],inv(self.world))
        y[:,[4,5,6,3]]=compose(left(inv(self.world),x[:,[4,5,6,3]]),self.body)
        y[:,7:10]=rotate(x[:,7:10],inv(self.body))
        return y
    def delta(self,t,m):
        dv=increment(t,m)
        return dv+(t[-1]-t)[:,None]*1.e-9*(self.g-G)
