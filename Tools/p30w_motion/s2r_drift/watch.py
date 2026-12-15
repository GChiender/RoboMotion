"""Simulator-only monitor. A good reading never creates movement authority."""
import math
from hashlib import sha256
import numpy as np
from s2r_handoff.brake import Brake
from s2r_jointloop.land import GeometryGate
from s2r_jointloop.land_camera import render


class Watch:
    def __init__(self):
        self.fault=self.last=self.start=self.first=self.previous=None
        self.distance=self.upper=self.yaw=None

    def update(self,t,zero,pair=None):
        if not self.fault:
            self.fault=self._next(t,zero,pair)
        return self.fault

    def _next(self,t,zero,pair):
        if type(t) is not int or (self.last is not None and t-self.last!=20):
            return 'tick_gap'
        self.last=t
        if not zero:
            self.start=self.previous=self.first=None
            self.distance=self.upper=self.yaw=None
            return
        if self.start is None:self.start=t
        if t==self.start or (t-self.start)%100:
            return 'scan_clock' if pair is not None else None
        if pair is None:return 'scan_missing'
        stamp,digest,r=pair
        if type(stamp) is not int or stamp!=t-100 or r.get('age_ms')!=100:return 'scan_clock'
        if not digest or digest==self.previous:return 'scan_repeat'
        self.previous=digest
        xy=r.get('xy_m')
        angle=r.get('yaw_rad')
        pad=r.get('position_pad_m')
        margin=r.get('yaw_pad_deg')
        if not isinstance(xy,(list,tuple)) or len(xy)!=2 or not all(
           type(x) in (int,float) and math.isfinite(x) for x in (*xy,angle,pad,margin)
        ) or min(pad,margin)<0:return 'scan_invalid'
        if r.get('conflict') is not False:return 'pose_conflict'
        if self.first is None:self.first=tuple(xy),angle,pad,margin
        p,h,u,v=self.first
        self.distance=math.dist(p,xy)
        self.upper=self.distance+u+pad
        self.yaw=abs(math.degrees(math.remainder(angle-h,math.tau)))+v+margin
        if self.upper>.05:return 'displacement'
        if self.yaw>5.:return 'rotation'


class Bounded(Brake):
    def reset(self):
        super().reset()
        self.unreliable=False

    def apply(self,cmd,q,v,mit):
        if np.max(abs(cmd))>1.e-10:
            return super().apply(cmd,q,v,mit)
        if not np.isfinite(q).all() or q.shape!=(4,):raise ValueError('wheel input')
        if self.unreliable or np.max(abs(q))>=12.49:
            self.reset()
            self.unreliable=True
            return mit
        return super().apply(cmd,q,v,mit)


def observe(t,gate,frame,estimate):
    stamp=frame['stamp_ms']
    fit=gate.check(t,frame,estimate,estimate)
    digest=sha256(frame['depth_mm'].tobytes()).hexdigest()
    return stamp,digest,fit
