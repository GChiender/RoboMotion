"""Orthographic depth observer. Excludes short objects by design. Never authorizes motion."""
from math import cos,sin,radians
import numpy as np
from s2r_crossing.vision import Observer

SCALE=32
MIN_HEIGHT=0.95
DIST=0.08
WIDTH=0.375
ROW=(np.arange(96,dtype=np.float32)-47.5)[:,None]/SCALE

def check(d):
    if (not isinstance(d,np.ndarray) or d.shape!=(96,160) or d.dtype.kind!='f'
            or not np.isfinite(d).all() or d.min()<=0):
        raise ValueError('invalid depth')

def world(depth,deg):
    """Height and along-route displacement from crossing center, meters."""
    check(depth)
    if deg not in (0,50):raise ValueError('view not calibrated')
    a=radians(deg)
    c,s=cos(a),sin(a)
    remaining=6-depth
    return c*remaining+s*ROW, c*ROW-s*remaining

class HeightObserver:
    """Rasterize elevated moving foreground onto the ground grid of the old observer."""
    def __init__(self,reference,deg,grade=(0.,0.)):
        world(reference,deg)
        self.deg=deg
        self.g_fwd,self.g_cross=grade
        self.shift=self.g_cross*(np.arange(160,dtype=np.float32)-79.5)/SCALE
        self.limit=reference.copy()-DIST
        self.track=Observer(np.zeros((96,160,3),np.uint8))

    def sample(self,t_ms,depth):
        h,f=world(depth,self.deg)
        h=h+self.g_fwd*f+self.shift
        valid=(depth<=self.limit)&(h>MIN_HEIGHT)&(abs(f)<WIDTH)
        plane=np.zeros((96,160,3),np.uint8)
        if valid.any():
            y,x=np.nonzero(valid)
            row=np.floor(48+SCALE*f[y,x]).astype(np.int32)
            plane[row,x]=255
        return self.track.sample(t_ms,plane)
