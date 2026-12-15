"""Axial reaction needed to explain recorded spin. No measured contact force assumed."""
import numpy as np
from s2r_contact.spin import changes
from s2r_contact.selection import I
from s2r_recheck.support import require


def average(t,edges,u,d):
    a,b,x=changes(t,edges,u,d)
    return b+(a-b)*(x/np.diff(t))


def balance(v,w,u,h):
    require(v.shape==w.shape and v[1:].shape==u.shape and h.ndim==2 and h.shape[0]==len(v)-1
          and np.all(h>0) and np.isfinite(v).all() and np.isfinite(w).all() and np.isfinite(u).all(),'layout')
    dt=h.sum(0)
    # I (wheel + carrier) + reflected motor inertia, differenced over the complete observed interval.
    momentum=(I+.015)*(v[-1]-v[0])+I*(w[-1]-w[0])
    vel=(v[:-1]+v[1:])/2
    motor=3.*(u-vel)
    require(np.max(abs(motor))<60.,'saturation')
    r=(momentum+np.sum(h*(.05*vel-motor),axis=0))/dt
    return tuple(r+.45*np.sum(h*np.where(abs(vel)<.05,side,np.sign(vel)),axis=0)/dt for side in (-1.,1.))
