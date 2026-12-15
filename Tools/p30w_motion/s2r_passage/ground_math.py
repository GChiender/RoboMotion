"""Only common 3→5 MIT transitions. No resampling across a gap."""
import numpy as np
MS=1_000_000

def edges(m):
    p=m[:,3::4]
    return np.flatnonzero(np.all(p[:-1,:,4]==3,1)&np.all(p[1:,:,4]==5,1)&np.all(p[1:,:,1]==0,1))+1

def span(t,a,b,g):
    if a>=b or a<t[0] or b>t[-1]:raise ValueError('coverage')
    i=t.searchsorted(a,'right')-1
    j=t.searchsorted(b)
    dt=np.diff(t[i:j+1])
    if not (len(dt) and np.all((dt>0)&(dt<=g))):raise ValueError('gap')
    return np.arange(i,j+1)

def cause(t,u,a,b):
    try:ix=span(t,a,b,100*MS)
    except ValueError as e:return str(e)
    return 'command' if np.any(u[ix[t[ix]<=b]]!=0) else 'ok'

def rotation(t,q,a,b):
    ix=span(t,a,b,20*MS)
    x,y,z,w=q[ix].T
    if not np.all(np.abs(x*x+y*y+z*z+w*w-1)<.01):raise ValueError('quaternion')
    heading=np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z))
    return float(np.degrees(np.diff(np.interp([0,b-a],t[ix]-a,heading))[0]))

def angle(t,w,a,b):
    ix=span(t,a,b,10*MS)
    knots=t[ix]-a
    ticks=np.r_[0,knots[1:-1],b-a]
    z=np.interp(ticks,knots,w[ix])
    return float(np.degrees(.5e-9*((z[:-1]+z[1:])@np.diff(ticks))))
