"""An auxiliary spatial concentration detector for band-limited updates."""
import numpy as np


def span(p):
    if p.sum()<6:
        return None
    axis=[]
    for a in (p.sum(1),p.sum(0)):
        lo,hi=np.searchsorted(a.cumsum(),np.array([.05,.95])*a.sum())
        axis.append(float(hi-lo)/len(a))
    return min(axis)


def feature(a,b):
    return span((a*b<0).sum(1).reshape(45,80))


def limit(values):
    return .9*min(v for v in values if v is not None)
