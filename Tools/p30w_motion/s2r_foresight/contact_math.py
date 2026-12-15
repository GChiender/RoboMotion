"""Timing, planar projection and cylinder geometry, independent of the solver."""
import numpy as np

def regimes(load,z):
    if (load.shape!=z.shape or load.ndim!=3 or load.shape[1:]!=(40,4) or
            not np.isfinite([load,z]).all() or load.min()<0):
        raise ValueError('invalid contact bins')
    return np.where(load.min(axis=1)>10,1,np.where((load.max(axis=1)==0)&(z.min(axis=1)>.001),-1,0))

def project(axis,velocity):
    if (velocity.shape!=axis.shape or axis.ndim!=2 or axis.shape[1]!=2 or
            not np.isfinite([axis,velocity]).all()):
        raise ValueError('horizontal pairs')
    h=np.linalg.norm(axis,axis=1)
    if h.min()<1.e-7:raise ValueError('vertical axle')
    a=axis/h[:,None]
    return np.c_[velocity[:,0]*a[:,1]-velocity[:,1]*a[:,0],(velocity*a).sum(1)]

def rim(z,axial_z,radius):
    return z-radius*np.sqrt(np.maximum(1.-axial_z**2,0))-.0225*np.abs(axial_z)

def correction(z,axial_z):
    if z.shape!=(4,) or axial_z.shape!=z.shape or not np.isfinite([z,axial_z]).all() or np.max(abs(axial_z))>=1:
        raise ValueError('four wheel plane')
    return (z-z.mean())/np.sqrt(1.-axial_z**2)
