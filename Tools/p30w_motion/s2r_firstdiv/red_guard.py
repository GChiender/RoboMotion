"""Decision input consists only of timestamped beam classifications in this simulator."""
from typing import NamedTuple
import numpy as np
from s2r_floorframe.guard import Watch
from s2r_floorframe.mask_live import FRONT

class View(NamedTuple):
    ms:int
    missing:np.ndarray
    short:np.ndarray

def adjacent(hit):
    return bool((hit[:-1]&hit[1:]).any() or (hit[-1] and hit[0]))

def combine(a,b,high):
    if a is None or b is None or high is None:return None
    for p in (a,b,high):
        if (any(x.dtype!=bool or x.shape!=(360,) for x in (p.short,p.missing)) or
                (p.short & p.missing).any()):
            raise ValueError('invalid view')
    stamp=a.ms if a.ms==b.ms==high.ms else -1
    blind=bool((FRONT & ((a.missing & b.missing) | high.missing)).any())
    return stamp,adjacent(a.short | b.short) or adjacent(high.short),blind

def pack(group):
    return [v.ms for v in group],np.packbits([[v.missing,v.short] for v in group],axis=2)

def unpack(stamps,bits):
    return tuple(View(int(ms),bad,hit) for ms,(bad,hit) in
                 zip(stamps,np.unpackbits(bits,axis=2).astype(bool),strict=True))
