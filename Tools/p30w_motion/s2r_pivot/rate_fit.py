"""One symmetric high-rate observation coefficient, evaluated only in simulation."""
import numpy as np

MS=1_000_000
RANGE=(.98,1.02)

def scale(u,k):
    if (u.ndim!=2 or u.shape[1]!=3 or not np.isfinite(u).all() or not RANGE[0]<=k<=RANGE[1]):
        raise ValueError('request')
    y=np.array(u,dtype=float,copy=True)
    f=np.clip((np.abs(y[:,2])-.30)/.80,0,1)
    y[:,2]*=1+(k-1)*f*f*(3-2*f)
    return y

def coefficient(rows):
    if len(rows)!=2 or sorted(r['event'] for r in rows)!=['D1L','D1R']:
        raise ValueError('D1 only')
    x=np.array([r['sim_rate'] for r in rows])
    y=np.array([r['real_rate'] for r in rows])
    sign=np.array([1 if r['event']=='D1L' else -1 for r in rows])
    if not (np.isfinite(x).all() and np.isfinite(y).all() and min(sign*x)>.8 and min(sign*y)>.8):
        raise ValueError('direction or coverage')
    gain=float((x@y)/(x@x))
    if not RANGE[0]<=gain<=RANGE[1]:raise ValueError('outside local range')
    return gain

def windows(on,off,mit):
    if not 0<on<on+1500*MS<off-1500*MS<off<mit<off+500*MS:raise ValueError('order')
    return [('start',on,on+1500*MS),('core',on+1500*MS,off-1500*MS),
            ('active',on,off),('ramp',off,mit),('stop',mit,mit+400*MS)]
