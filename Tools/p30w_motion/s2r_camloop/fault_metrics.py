"""Timing summaries. Half-open masks on the causal 20 ms control clock."""
import math
import numpy as np

def transitions(active,onset,arrival):
    if onset%20 or arrival%20 or not 0<onset<arrival<=20*len(active):
        raise ValueError('control interval')
    a=np.asarray(active,dtype=bool)
    ix=np.flatnonzero(~a[:-1]&a[1:])+1
    return next((int(i)*20 for i in ix if onset<=i*20<arrival),None)

def stationary(active,entry):
    if entry is None:return None
    i=np.flatnonzero(active[:math.ceil(entry/20)])
    return (int(i[-1])+1)*20 if len(i) else 0
def rested_start(active,onset,arrival):
    transitions(active,onset,arrival)
    a=np.asarray(active,dtype=bool)
    return next((i*20 for i in range(max(25,onset//20),arrival//20)
                 if a[i] and not a[i-25:i].any()),None)
