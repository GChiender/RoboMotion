"""Division-model optics in the archived 640 by 360 tracking coordinates."""
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_reserve.cam_math import ray as bearings, mount, CENTER

OLD_F=320./np.tan(np.radians(59.))


def fov(f,k,half):
    """Pixel boundaries, not the centres of the outermost pixels."""
    if not np.isfinite([f,k,half]).all() or f<=0 or half<=0:raise ValueError('extent')
    r=half/f
    if abs(k)*r*r>=1:raise ValueError('fold')
    return float(2*np.degrees(np.arctan2(r,1+k*r*r)))


def project(xyz,f,k):
    """Analytic inverse of (p_x,p_y,1+k|p|²). Undefined bearings remain missing."""
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite([f,k]).all() or f<=0
            or not np.isfinite(xyz).all()):raise ValueError('rays')
    z=xyz[:,2]
    rad=z*z-4*k*(xyz[:,0]**2+xyz[:,1]**2)
    keep=(z>0)&(rad>0)
    out=np.full((len(xyz),2),np.nan)
    scale=2*f/(z[keep]+np.sqrt(rad[keep]))
    out[keep]=xyz[keep,:2]*scale[:,None]+CENTER
    return out


def predict(uv,gyro,cam,f,k,angles):
    """Static distant points, known body rotation in radians. No fitted translation."""
    if gyro.shape!=(len(uv),3):raise ValueError('gyro')
    body=mount(cam,angles)
    start=bearings(uv,f,k)@body
    end=Rotation.from_rotvec(-gyro).apply(start)
    return project(end@body.T,f,k)


def skew(rear,front):
    """Same sequence numbers in a single boot. Return signed rear minus front time."""
    for z in (rear,front):
        if (z.ndim!=2 or z.shape[0]!=2 or not np.issubdtype(z.dtype,np.signedinteger)
                or np.any(np.diff(z,axis=1)<=0)):raise ValueError('nonmonotone')
    ids,a,b=np.intersect1d(rear[0],front[0],return_indices=True)
    if not len(ids):raise ValueError('unpaired')
    return ids,rear[1,a]-front[1,b]
