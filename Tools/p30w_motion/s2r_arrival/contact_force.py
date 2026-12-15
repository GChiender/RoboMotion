"""Map a horizontal contact force to its axle-torque and lateral directions."""
import numpy as np

def interval(q,capacity):
    q,capacity=np.broadcast_arrays(q,capacity)
    if not np.isfinite([q,capacity]).all() or np.any(capacity<0) or np.any(abs(q)>capacity+1e-7):
        raise ValueError('force outside friction disk')
    return np.sqrt(np.maximum(capacity**2-q**2,0.))

def directions(axes,radii):
    if axes.shape!=radii.shape or axes.ndim!=2 or axes.shape[1]!=3 or not np.isfinite([axes,radii]).all():
        raise ValueError('axle geometry')
    t=np.cross(axes,radii)
    t[:,2]=0.
    norm=np.linalg.norm(t,axis=1)
    if (norm<1e-6).any():raise ValueError('singular torque')
    t=t/norm[:,None]
    return t,np.cross([0.,0.,1.],t)

def moments(arms,forces):
    if arms.shape!=forces.shape or arms.ndim!=2 or arms.shape[1]!=3:
        raise ValueError('3d vectors')
    return np.cross(arms,forces)

def grid():
    return [(0.,0.)]+[(x,y) for a in (.2,.5) for x in (-a,0.,a) for y in (-a,0.,a) if x or y]
