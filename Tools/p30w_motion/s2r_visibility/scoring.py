"""Post-hoc interval scoring on controller timestamps, without supplying any pose to control."""
import numpy as np

def stable_index(peak,spin,first,end):
    valid=((peak<=.01)&(spin<=.05)&(peak>=0)&(spin>=0))[first:end]
    if len(valid)<25:return None
    hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,25).all(axis=1))
    return first+int(hits[0])+25 if len(hits) else None
