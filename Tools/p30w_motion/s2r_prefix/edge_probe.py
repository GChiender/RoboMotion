"""Controlled differences from simultaneous MIT publications, no device IO."""
import numpy as np
from s2r_clock.edge import MS,need


def inspect(t,stop,v,sign,limit):
    """Same sample clock. All, minus one, one alone, no update."""
    need(t.ndim==1 and t.dtype==np.int64 and len(t) and np.all(np.diff(t)>0) and
         t[0]>=0 and isinstance(stop,(int,np.integer)) and stop>0,'response clock')
    need(v.shape==(4,len(t)) and np.isfinite(v).all() and abs(sign)==1 and
         np.isfinite(limit) and limit>0,'threshold')
    length=t.searchsorted(stop)
    full,without,isolated,fixed=v[:,:length]
    result={}
    for key,x in [('full',full),('without',without),('isolated',isolated),('fixed',fixed),
                  ('own',full-without),('alone',isolated-fixed),('others',without-fixed)]:
        for suffix,direction in [('_ms',sign),('_back_ms',-sign)]:
            test=x*direction>=limit
            ix=np.flatnonzero(test[:-2]&test[1:-1]&test[2:])
            result[key+suffix]=t[ix[0]]/MS if len(ix) else None
    return result


def held(tx,u,t,delay):
    need(all(a.ndim==1 and a.dtype==np.int64 and len(a) and np.all(np.diff(a)>0)
             for a in (t,tx)) and u.shape==(len(tx),16,6) and np.isfinite(u).all() and
         delay.shape==(16,) and delay.dtype==np.int64 and (delay>=0).all(),'tape')
    ix=tx.searchsorted(t[:,None]-delay,'right')-1
    need(ix.min()>=0,'no command before initial state')
    return u[ix,np.arange(16)]


def freeze(u,k,mode,j):
    need(u.ndim==3 and u.shape[1:]==(16,6) and 0<k<len(u) and 0<=j<16,'branch')
    mask=np.arange(16)
    select={'without':mask==j,'isolated':mask!=j,'fixed':mask>=0}
    need(mode in select,'unknown arm')
    w=u.copy()
    active=select[mode]
    w[k:,active,:]=w[k-1,active,:]
    return w
