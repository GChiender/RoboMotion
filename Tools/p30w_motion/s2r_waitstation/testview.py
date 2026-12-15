"""Independent integer, batched scoring of the extra veto on the guard trial only."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from s2r_blind.audit import scores
from s2r_crossing import metrics

def rescore(rgb,lookout):
    raw,initial=scores(rgb,lookout)
    changed=initial.copy()
    ix=np.flatnonzero((initial==0)&lookout)
    col=np.r_[0:12,84:96]
    t=np.arange(54,dtype=np.int32)[None,:,None,None]
    for start in range(0,len(ix),128):
        sel=ix[start:start+128]
        z=rgb[sel][:,:,col,:].astype(np.int32)
        delta=np.abs(53*z-((53-t)*z[:,:1]+t*z[:,-1:]))
        yes=(delta.max(axis=(1,3))<=159).reshape(len(sel),2,12)
        changed[sel[(yes.sum(axis=2)>=10).any(axis=1)]]=2
    return raw,changed

@contextmanager
def verify_mode(mode):
    if mode=='guard':
        with patch.object(metrics,'scores',rescore):yield
    else:yield
