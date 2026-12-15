"""Initial-state uncertainty hypotheses for the historical in-place turn windows."""
import numpy as np

SCALE = .04
HEIGHT = .008
NAMES = ('fit1','full','instant','history','fore','aft','left','right')
FORECAST = ('forward_mean','planar_mean')
MIX = np.array([[4.,1.,1.,0.,0.],[2.,1.,1.,1.,1.]])/6.


def estimate(values, gaps):
    """One unit of zero-speed prior precision and four soft rolling observations."""
    v, h = map(np.asarray,(values,gaps))
    if (v.shape not in ((1,4),(5,4)) or v.shape != h.shape or
            not np.isfinite([v,h]).all()):
        raise ValueError('one or five snapshots of all four wheels required')
    recency = .5**np.arange(len(v))
    recency /= recency.sum()
    support = np.exp((h.min(axis=1,keepdims=True)-h)/HEIGHT)
    weights = recency[:,None]*support/(1+(v/SCALE)**2)
    precision = 1.+weights.sum()
    return (weights*v).sum()/precision, SCALE/np.sqrt(precision), weights


def points(values,gaps):
    mean, sd, weights = estimate(values,gaps)
    instant = estimate(values[:1],gaps[:1])[0]
    dx, dy = np.sqrt(3)*np.array([sd,SCALE])
    states = np.array([[instant,0],[mean,0],[mean+dx,0],[mean-dx,0],
                       [mean,dy],[mean,-dy]])
    return states, weights


def forecast(trajectory):
    """Append readout expectations only, with quaternion sign aligned to the centre."""
    if trajectory.ndim != 4 or trajectory.shape[1:] != (len(NAMES),11,42):
        raise ValueError('shape')
    components = trajectory[:,3:].copy()
    q = components[:,:,:,3:7]
    q *= np.where((q*q[:,:1]).sum(-1,keepdims=True)<0,-1,1)
    result = np.einsum('rm,nmtk->nrtk',MIX,components)
    norm = np.linalg.norm(result[:,:,:,3:7],axis=-1,keepdims=True)
    if not np.isfinite(result).all() or norm.min()<.5:
        raise ValueError('invalid or incoherent attitude')
    result[:,:,:,3:7] /= norm
    return np.concatenate([trajectory,result],axis=1)


def query(clock, at, budget):
    """Latest strictly older sample at five board times, newest first."""
    q = at-20_000_000*np.arange(5)
    if np.any(np.diff(clock)<=0):
        raise ValueError('clock')
    idx = np.searchsorted(clock,q)-1
    if np.any(idx<0) or np.any(q-clock[idx]>budget):
        raise ValueError('stale')
    return idx


def decision(scores):
    """Compare two prespecified hypotheses per split, with no best-of selection."""
    if scores.shape != (3,len(NAMES)+len(FORECAST),3,5) or not np.isfinite(scores).all() or (scores<=0).any():
        raise ValueError('metric coverage')
    ratios = scores / scores[:,1:2]
    result = {}
    for i in (3,9):
        ratio = ratios[:,i]
        wheel = ratio[:,:,0].mean()
        worst = ratio.max()
        result[(NAMES+FORECAST)[i]] = dict(wheel=float(wheel), worst=float(worst),
                                            passes=bool(wheel<1. and worst<=1.05))
    return result
