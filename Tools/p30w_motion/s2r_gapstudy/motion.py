"""Offline scheduling of MIT publications in a clock sensitivity study."""
import numpy as np

MS=1_000_000

def projection(nominal, arrivals, policy):
    """Map every new publication back to the command available at that instant."""
    for x in nominal,arrivals:
        if x.dtype!=np.int64 or x.ndim!=1 or len(x)<2 or x[0]<0 or np.any(np.diff(x)<=0):
            raise ValueError('integer clock')
    if nominal[0]!=arrivals[0] or nominal[-1]<arrivals[-1] or np.max(np.diff(nominal))>4*MS:
        raise ValueError('uncovered or corrupt original clock')
    if policy=='latest':
        return np.searchsorted(nominal,arrivals,'right')-1
    if policy!='queue' or len(arrivals)>len(nominal) or np.any(nominal[:len(arrivals)]>arrivals):
        raise ValueError('unknown mapping or lookahead')
    return np.arange(len(arrivals))

def relative(a,b):
    from s2r import yaw
    def raw(x):
        v=np.degrees(yaw(x))
        return v-v[0]
    return raw(a),raw(b)
