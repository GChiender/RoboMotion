"""Synthetic camera samples. A near-plane occluder never receives the detector output."""
import numpy as np
from s2r_lighting.scene import LENS
from s2r_scenecam.world import pose_at

def sample(poses,ms,cam):
    if type(ms) is not int or not 0<=ms or ms%100 or ms//20+1>=len(poses):raise ValueError("clock")
    idx=ms//20
    return pose_at(poses[idx],poses[idx+1],cam)

def cover(rgb,material,width):
    if (type(width) is not int or not 6<=width<=18 or rgb.shape!=(54,96,3) or
        rgb.dtype!=np.uint8):raise ValueError("cover")
    v,u=np.indices((54,96))
    f,k,_=LENS[0]
    x=(u-47.5)/f
    y=(v-26.5)/f
    scale=.05/(1+k*(x*x+y*y))
    X=x*scale
    Y=y*scale
    edge=(X[:,95-width].max()+X[:,96-width].min())/2
    hit=X>=edge
    out=rgb.copy()
    if material=="open":hit[:]=False
    elif material=="black":out[hit]=0
    elif material=="grey":out[hit]=100
    elif material=="stripe":out[hit]=np.where(np.abs(Y[hit,None])<.0025,220,100)
    elif material=="ramp":out[hit]=np.rint(120+2000*Y[hit,None]).astype(np.uint8)
    else:raise ValueError("material")
    return out,hit
