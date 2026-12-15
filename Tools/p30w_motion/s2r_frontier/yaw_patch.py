"""Offline packet transforms and independent verification functions."""
import numpy as np


def correct(packet,i,bank):
    if (packet.shape!=(16,6) or bank.shape!=(5,12) or type(i)!=int or i<0
            or not np.isfinite(packet).all() or not np.isfinite(bank).all()):
        raise ValueError("bad intervention")
    out=packet.copy()
    if i<5:
        out[:12,0]+=bank[i]
    return out


def transfer(event,wz,bank,kind):
    if (event not in (1,2,3,4) or not np.isfinite(wz) or abs(wz)<.05
            or kind not in ('none','full','wrong','hip','rest')):
        raise ValueError("direction or condition")
    if kind=='none':
        return np.zeros((5,12))
    first=3 if event<=2 else 1
    if set(bank)!={first,first+1}:
        raise ValueError("opposite historical fold only")
    other=first+int((wz<0)^(kind=='wrong'))
    out=bank[other].copy()
    if kind=='hip':out[:,4:]=0
    if kind=='rest':out[:,:4]=0
    return out


def check(h,at):
    for stream in ('state','imu','target'):
        clock=h[stream+'_board_ns']
        if clock.ndim!=1 or len(clock)!=20 or not (np.diff(clock)>0).all() or clock[-1]>=at:
            raise ValueError('strict prefix only')


def impulse(loads,ms):
    if loads.shape!=(400,4,5) or not 0<=ms<=200 or not np.isfinite(loads).all():
        raise ValueError('support interval')
    return (loads*np.clip(2*ms-np.arange(400),0,1)[:,None,None]).sum(0)*.0005


def first_loaded(force):
    if force.shape!=(400,) or not np.isfinite(force).all():
        raise ValueError('normal force series')
    i=np.flatnonzero(np.convolve(force,np.ones(4)*.25,'valid')>=35.)
    return (int(i[0])+4)*.5 if i.size else None


def budget(impulse_Ns,radius_m,mu):
    if not np.isfinite([impulse_Ns,radius_m,mu]).all() or min(impulse_Ns,radius_m,mu)<0:
        raise ValueError("load, radius and coefficient must be finite and nonnegative")
    return impulse_Ns*radius_m*mu
