"""Readout error split and exact six-axis base wrench constraint. SI units."""
import numpy as np


def equilibrium(j,b):
    """Constrain base generalized wrench exactly, then minimize joint effort mismatch."""
    if j.ndim!=2 or len(j)!=len(b) or not np.isfinite(j).all() or not np.isfinite(b).all():
        raise ValueError('wrench data')
    base=j[:6]
    x,_,rank,_=np.linalg.lstsq(base,b[:6],rcond=None)
    if rank!=6:raise ValueError('unidentifiable base')
    kernel=np.linalg.svd(base,full_matrices=True)[2][6:].T
    v,_,rank,_=np.linalg.lstsq(j[6:]@kernel,b[6:]-j[6:]@x,rcond=None)
    if rank!=kernel.shape[1]:raise ValueError('unidentifiable load')
    force=x+kernel@v
    np.testing.assert_allclose(base@force,b[:6],atol=1e-8,rtol=0)
    return force


def drive(u,q,dq,limit):
    """MIT position, velocity, feedforward, kp, kd, max_effort."""
    if u.shape[-1]!=6 or np.any(u[...,3:5]<0) or not np.isfinite(u).all():
        raise ValueError('MIT ordering')
    reach=np.minimum(u[...,5],limit)
    if np.any(reach<=0):raise ValueError('limit')
    x,v,ff,kp,kd,_=np.moveaxis(u,-1,0)
    return np.clip(ff+kp*(x-q)+kd*(v-dq),-reach,reach)


def pieces(sim,feedback,held,native):
    result=(sim-feedback,sim-held,held-native,native-feedback)
    np.testing.assert_allclose(result[0],sum(result[1:]),rtol=0,atol=1e-11)
    return result


def index(t,stamps,delay):
    """Board send times, with strictly nonnegative delay in 500 µs ticks."""
    if np.any(delay<0) or np.any(np.diff(t)<=0) or np.any(np.diff(stamps)<=0):
        raise ValueError('clock')
    q=stamps[:,None]-delay*500000
    ids=t.searchsorted(q,'right')-1
    if ids.min()<0 or np.any(q-t[ids]>4000000) or np.any(np.diff(t[ids.min():ids.max()+1])>4000000):
        raise ValueError('source gap')
    return ids


def projection(j,g):
    """Minimize the joint correction while allowing the base height to float."""
    centered=j-j.mean(axis=0)
    dq,_,rank,_=np.linalg.lstsq(centered,g-g.mean(),rcond=1e-10)
    if rank!=3:raise ValueError('wheel support rank')
    dz=np.mean(g-j@dq)
    return dq,dz


def observed(q,bias):
    if bias.shape!=(16,) or np.any(bias[12:]!=0.) or not np.isfinite(bias).all():
        raise ValueError('only leg encoder offsets')
    return q-bias


def fixed(donor,stamp,axis):
    date,order,offset=donor
    if not date<stamp or tuple(order)!=tuple(axis):raise ValueError('fixed source is later or misordered')
    return offset.copy()
