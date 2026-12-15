"""Compare clock hypotheses on real visual motion without changing any timestamp."""
import numpy as np
from s2r_clock.image import Gyro, GRID, MS, predictions
from s2r_rgb.inputs import require


def windows(t,z):
    require(len(t)==len(z) and np.all(np.diff(t)>0) and np.isfinite(z).all(),'imu')
    hits=t[abs(z)>.5]
    return [(int(x[0]),int(x[-1])) for x in np.split(hits,np.flatnonzero(np.diff(hits)>1700*MS)+1) if x.size]


def transfer(seq,b,q):
    require(len(seq)==len(b)==len(q) and np.all(np.diff(seq)==1)
            and np.all(np.diff(b)>0) and np.all(q>=0),'discontinuity')
    return q[:-1]-np.diff(b)


def curve(t,w,x,y):
    return predictions(Gyro(t,w),x,y)


def nomination(y,x,rescale=False):
    require(y.shape==(len(GRID),len(x)) and len(x) and np.isfinite(y).all() and np.isfinite(x).all(),'misaligned')
    if rescale:
        require(x@x>1e-12,'no visual motion')
        alpha=np.maximum(0.,(y@x)/(x@x))
        require(alpha.max()>0,'no positive scale')
    else:
        alpha=np.ones(len(GRID))
    rms=np.sqrt(np.mean((y-alpha[:,None]*x)**2,axis=1))
    j=np.argmin(rms)
    near=GRID[rms<=rms.min()*1.05+1e-12]
    return dict(best_ms=None if np.ptp(rms)<1e-10 else int(GRID[j]),lo_ms=int(near[0]),
                hi_ms=int(near[-1]),minimum=float(rms[j]),scale=float(alpha[j]),
                zero=float(rms[150]),locked=float(rms[161]),early=float(rms[50]),
                late=float(rms[250]),late70=float(rms[220]),late70_min=float(rms[220:].min()))
