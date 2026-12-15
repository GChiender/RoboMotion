"""Offline orthographic range-array model. No floorplan occupancy enters observe()."""
from itertools import pairwise
import numpy as np
from s2r_obstruction.route import RADIUS
from .frame_delay import require

CELLS_PER_M=40
FLOOR_MM=3600

def _axes(size):
    width,height=np.asarray(size,float)*CELLS_PER_M
    require(all(0<n<=4000 and abs(round(n)-n)<1e-6 for n in (width,height)),'coverage')
    return ((np.arange(round(width))+.5)/CELLS_PER_M,
            (np.arange(round(height))+.5)/CELLS_PER_M)

def footprint(size,leg):
    """The route is available to the agent. Cover every segment plus round caps."""
    x,y=_axes(size)
    points=np.asarray(leg,float)
    require(points.ndim==2 and points.shape[1]==2 and len(points)>1 and
            np.isfinite(points).all() and np.all(points>=RADIUS-1e-9) and
            np.all(points<=np.asarray(size)-RADIUS+1e-9),'invalid route')
    mask=np.zeros((len(y),len(x)),bool)
    for (a,b),(u,v) in pairwise(points):
        dx,dy=u-a,v-b
        norm=dx*dx+dy*dy
        require(norm>1e-10,'zero length')
        t=np.clip(((x-a)*dx+(y[:,None]-b)*dy)/norm,0.,1.)
        mask|=((x-a-dx*t)**2+(y[:,None]-b-dy*t)**2<RADIUS**2)
    require(mask.any(),'empty')
    return mask

def project(size,boxes,seed):
    """Sensor-side vertical rays. Use only the nearest visible top surface."""
    x,y=_axes(size)
    depth=np.full((len(y),len(x)),FLOOR_MM,dtype=np.int32)
    for a,b,c,d,top in boxes:
        require(a<c and b<d and 0<top*1000<FLOOR_MM,'geometry')
        cols=np.where((a<=x)&(x<=c))[0]
        rows=np.where((b<=y)&(y<=d))[0]
        area=np.ix_(rows,cols)
        depth[area]=np.minimum(depth[area],FLOOR_MM-round(top*1000))
    noise=np.random.default_rng(seed).integers(-5,6,size=depth.shape,dtype=np.int16)
    return np.clip(depth+noise,0,65535).astype(np.uint16)

def observe(mask,pixels):
    """Control-side range check. A blind or ambiguous cell cannot certify clearance."""
    if (type(mask) is not np.ndarray or mask.ndim!=2 or mask.dtype!=bool or not mask.any()
        or type(pixels) is not np.ndarray or pixels.dtype!=np.uint16 or pixels.shape!=mask.shape):
        return 'unknown',0
    sample=pixels[mask].astype(np.int32)
    if np.any(sample==0) or np.any(sample>FLOOR_MM+10):return 'unknown',0
    hits=int(np.count_nonzero(sample<=FLOOR_MM-80))
    if hits:return 'occupied',hits
    return ('unknown' if np.any(sample<FLOOR_MM-10) else 'clear'),0
