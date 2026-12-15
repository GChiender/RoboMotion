"""Offline stop camera. The regular navigation camera keeps its original calibration."""
from contextlib import contextmanager
from unittest.mock import patch
import math
import numpy as np
from s2r_jointloop import land,land_camera
from s2r_drift import watch

CAL='sim-equidistant-150-dual-193-axial-v1'
FAR_MM=1000*land.MAX_D/math.cos(math.radians(55))

def rays():
    return np.tan(np.deg2rad(np.linspace(-75.,75.,land.WIDTH)))

def clipped(z):
    if z.shape!=(2,land.WIDTH) or z.dtype!=np.uint16:raise ValueError('depth format')
    return np.where(z*np.hypot(1.,rays())<=FAR_MM,z,np.uint16(0))

@contextmanager
def camera():
    """Use in a single simulation worker inside mount(45). Patch only during projection or fitting."""
    render,observe=watch.render,watch.observe
    slope=rays()
    def image(scene,at,pose,seed):
        with patch.multiple(land_camera,SLOPES=slope,CALIBRATION=CAL):
            frame=render(scene,at,pose,seed=seed)
        frame['depth_mm']=clipped(frame['depth_mm'])
        return frame

    def align(t,gate,frame,prior):
        with patch.multiple(land,SLOPES=slope,CALIBRATION=CAL):
            return observe(t,gate,frame,prior)
    with patch.multiple(watch,render=image,observe=align):
        yield
