"""Offline veto across the original co-axial pair and independent left-hand view."""
import numpy as np
from s2r_firstdiv import red_guard as rg
FORWARD=(np.arange(360)<=90)|(np.arange(360)>=270)

def combine(a,b,high,side):
    base=rg.combine(a,b,high)
    if base is None or side is None:return None
    # Both beams must belong to the same optical origin, even at the angular seam.
    if (any(x.dtype!=bool or x.shape!=(360,) for x in (side.short,side.missing))
            or (side.short&side.missing).any()):
        raise ValueError('invalid side view')
    stamp=base[0] if base[0]==side.ms else -1
    return (stamp,base[1] or rg.adjacent(side.short),
            base[2] or bool((side.missing&FORWARD).any()))

def encode(packet):
    missing=rg.View(-1,np.ones(360,bool),np.zeros(360,bool))
    return rg.pack(tuple(missing if v is None else v for v in packet))
