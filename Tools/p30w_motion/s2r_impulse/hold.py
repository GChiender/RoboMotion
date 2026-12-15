"""Interventions on frozen 16-joint MIT traces. All timestamps in board ns."""
from math import comb
import numpy as np


def isolate(tape,before,mask):
    """Control for hip, thigh and calf target changes, and wheel feed-forward."""
    if (tape.ndim!=3 or tape.shape[1:]!=(16,6) or len(tape)==0 or before.shape!=(16,6)
            or type(mask)!=int or mask not in range(16)
            or not np.isfinite(before).all() or not np.isfinite(tape).all()):
        raise ValueError('invalid MIT tape')
    wheel=tape[:,12:]
    if (wheel[:,:,1].any() or wheel[:,:,3].any() or not (wheel[:,:,4]==5).all()
            or before[12:,[1,3]].any() or not (before[12:,4]==5).all()
            or not np.all(tape[:,:12,1:]==before[:12,1:])
            or not np.all(wheel[:,:,[0,1,3,4,5]]==before[12:,[0,1,3,4,5]])
            or (tape[:,:,5]<=0).any()):
        raise ValueError('outside kd5 or mixed control intervention')
    out=tape.copy()
    for j in range(3):
        sl=slice(j*4,j*4+4)
        if not mask&(1<<j):
            out[:,sl,0]=before[sl,0]
    if not mask&8:
        out[:,12:,2]=0.
    return out


def share(values):
    """Average marginal contribution over all orders. Axis 0 indexes subset masks."""
    n=len(values)
    if n not in (8,16) or not np.isfinite(values).all():
        raise ValueError('incomplete or invalid subset table')
    p=n.bit_length()-1
    values=np.asarray(values,float)
    terms=[]
    for j in range(p):
        terms.append(sum((values[i|(1<<j)]-values[i])/(p*comb(p-1,i.bit_count()))
                         for i in range(n) if not i&(1<<j)))
    terms=np.array(terms)
    np.testing.assert_allclose(terms.sum(axis=0),values[-1]-values[0],rtol=1.e-10,atol=1.e-12)
    return terms


def crossing(t,x,on,end,perturb=0.):
    """First three consecutive above-threshold samples in [on,end], inclusive."""
    if (t.dtype!=np.int64 or t.ndim!=1 or not len(t) or t.shape!=x.shape or not np.isfinite(x).all()
            or not np.isfinite(perturb) or on>end or t[0]>on or t[-1]<end
            or np.any(np.diff(t)<=0) or np.any(np.diff(t)>4_000_000)):
        raise ValueError('missing coverage, malformed clock or signal')
    over=(np.abs(x)+perturb>.05)&(t>=on)&(t<=end)
    hits=np.flatnonzero(over[:-2]&over[1:-1]&over[2:])
    if not len(hits):return None
    k=hits[0]
    return (float((t[k]-on)/1.e6),float((t[k+2]-on)/1.e6))

def verify_contacts(ids,dims,geoms,normal):
    """Map physical geom ids to FL FR RL RR. Contact order differs from joint order."""
    if (geoms.shape!=(4,) or len(set(geoms))!=4 or not set(normal)<=set(range(4))
            or ids.shape!=(len(dims),2) or ids[:,0].any() or set(ids[:,1])!=set(geoms)):
        raise ValueError('unknown or missing contact')
    expected=np.full(len(ids),3)
    for k in normal:expected[ids[:,1]==geoms[k]]=1
    if not np.array_equal(dims,expected):raise ValueError('unintended contact dimension')
    return len(ids)

def project(axis,arm,frame,forces):
    """First frame row is contact normal. Last two are tangent vectors."""
    if (axis.shape[-1:]!=(3,) or axis.shape!=arm.shape or axis.shape!=forces.shape or
            frame.shape!=axis.shape+(3,) or not all(np.isfinite(v).all() for v in [axis,arm,frame,forces])):
        raise ValueError('invalid projection')
    components=np.einsum('...ij,...j->...i',frame,np.cross(axis,arm))*forces
    return np.stack((components[...,0],components[...,1:].sum(axis=-1)),axis=-1)
