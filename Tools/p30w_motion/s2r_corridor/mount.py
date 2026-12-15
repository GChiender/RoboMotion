"""Test-local extrinsic for the virtual stop monitor. Restore on every exit."""
from contextlib import contextmanager
from unittest.mock import patch
import math
import numpy as np
import mujoco
from s2r_drift import watch
from s2r_jointloop.land import wrap

@contextmanager
def mount(angle):
    if type(angle) is not int or angle not in (0,45):
        raise ValueError('unsupported projection')
    if not angle:
        yield
        return
    original,observe=watch.render,watch.observe
    theta=math.radians(angle)
    rotation=np.array([math.cos(theta/2),0.,0.,math.sin(theta/2)])

    def render(scene,at,pose,seed):
        changed=pose.copy()
        mujoco.mju_mulQuat(changed[3:],pose[3:],rotation)
        return original(scene,at,changed,seed=seed)

    def diagonal(now,gate,frame,prior):
        stamp,digest,r=observe(now,gate,frame,[*prior[:2],wrap(prior[2]+theta)])
        if r['yaw_rad'] is not None:
            r['yaw_rad']=wrap(r['yaw_rad']-theta)
        return stamp,digest,r

    with patch.object(watch,'render',render),patch.object(watch,'observe',diagonal):
        yield
