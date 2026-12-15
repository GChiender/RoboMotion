"""Simulation only. No control interfaces."""
import numpy as np
MODES=('full','legs','wheels','common','history','common_history')
BASE=np.array([8]*4+[0]*8+[11]*4)
def delays(mode):
    if mode not in MODES:
        raise ValueError('unregistered delay intervention')
    d=BASE.copy()
    if mode in ('legs','common','common_history'):d[:12]=10
    if mode in ('wheels','common','common_history'):d[-4:]=10
    return d
