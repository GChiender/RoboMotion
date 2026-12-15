"""True after 25 complete, consecutive 20 ms intervals, each with all 40 substeps valid."""
import numpy as np


def settled(v,w):
    if v.shape!=w.shape or v.ndim!=1 or not np.isfinite([v,w]).all() or (v<0).any() or (w<0).any():
        raise ValueError('invalid peak')
    result=np.zeros(len(v),bool)
    good=(v<=.01)&(w<=.05)
    if len(v)>=25:
        result[24:]=np.lib.stride_tricks.sliding_window_view(good,25).all(1)
    return result
