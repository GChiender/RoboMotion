"""Shadow-only veto for low-curvature vertical edge patterns."""
from s2r_blind.observe import classify
import numpy as np

ROWS=np.arange(54,dtype=np.int16)[:,None,None]

def linear(rgb):
    """Reject a 10/12 affine edge. Residual at any channel or row cannot exceed 3 DN."""
    for edge in (rgb[:,:12],rgb[:,84:]):
        x=edge.astype(np.int16)
        delta=x[-1]-x[0]
        diff=x-x[:1]
        error=53*diff-ROWS*delta
        if (np.abs(error).max(axis=(0,2))<=3*53).sum()>=10:return True
    return False

def guard(frame,baseline):
    old=classify(frame,baseline)
    if old:return old
    return 2 if linear(np.asarray(frame)) else 0
