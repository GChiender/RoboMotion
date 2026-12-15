"""Opening packet contract. No interpolation through the first simulated tick."""
import numpy as np
from s2r_passage.ground_raw import NAMES,MS

def before(t,a,age):
    if t.ndim!=1 or t.dtype.kind!='i' or np.any(t[1:]<=t[:-1]):
        raise ValueError('order')
    j=int(t.searchsorted(a))-1
    if j<0 or not 0<int(a)-int(t[j])<=age:raise ValueError('age')
    return j

STREAMS=(('send_ns',4,('q','dq')),('raw_imu_send_ns',10,('raw_imu',)),
         ('raw_target_send_ns',4,('raw_target',)),('cmd_t',100,('cmd',)))

def prefix(raw,start):
    result={'joint_names':list(raw['joint_names'])}
    if result['joint_names']!=list(NAMES):raise ValueError('axis order')
    for name,gap,fields in STREAMS:
        t=raw[name]
        stop=before(t,start,gap*MS)+1
        left=t[:stop].searchsorted(start-31000*MS)
        result[name]=t[left:stop].copy()
        for k in fields:
            x=raw[k][left:stop]
            if len(x)!=stop-left or not np.isfinite(x).all():raise ValueError('invalid '+k)
            result[k]=x.copy()
    return result
