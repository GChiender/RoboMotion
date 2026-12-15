"""Strict sensor cutoffs and byte comparisons for blind reconstruction."""
import numpy as np

SHAPES={'state':(20,16,7),'imu':(20,10),'target':(20,16,6)}
CHANNELS={'at',*SHAPES,*(k+'_board_ns' for k in SHAPES)}


def increasing(t):
    return t.ndim==1 and t.dtype==np.int64 and bool(np.all(t[1:]>t[:-1]))


def prefix_ids(clock,arrival,cut,observed,strict=True):
    if clock.shape!=arrival.shape or not increasing(clock) or not increasing(arrival):
        raise ValueError('clocks')
    idx=np.flatnonzero((clock<cut)&((arrival<observed) if strict else True))[-20:]
    if len(idx)!=20:raise ValueError('prefix length')
    return idx


def validate(arrays):
    if (set(arrays)!=CHANNELS or arrays['at'].shape!=()
            or arrays['at'].dtype!=np.int64):return False
    for k,shape in SHAPES.items():
        t=arrays[k+'_board_ns'];x=arrays[k]
        if (not increasing(t) or t.shape!=(20,) or t[-1]>=arrays['at']
                or int(arrays["at"])-int(t[-1])>(10 if k=="imu" else 4)*1_000_000
                or x.shape!=shape or x.dtype!=np.float64 or not np.isfinite(x).all()):return False
    return True


def exact(left,right):
    return (left.shape==right.shape and left.dtype==right.dtype and not left.dtype.hasobject
            and left.tobytes()==right.tobytes())
