"""Integer clocks, strictly pre-initialization windows, and a common sensor convention."""
import numpy as np

MS=1000000
def _clock(t):
    if t.ndim!=1 or len(t)<2 or t.dtype.kind!='i' or np.any(t[1:]<=t[:-1]):
        raise ValueError('strict signed nanosecond clock required')

def grid(t,lead):
    _clock(t)
    if type(lead) is not int or lead<0 or lead%10 or np.any(np.diff(t)!=20*MS):
        raise ValueError('phase')
    return np.arange(t[0]-lead*MS,t[-1]+20*MS,20*MS,dtype=np.int64)

def before(t,end,width,limit):
    _clock(t)
    left=end-width*MS
    a,b=t.searchsorted([left,end])
    if b<=a or max(np.diff(t[a:b],prepend=left,append=end))>limit*MS:
        raise ValueError('preparation gap')
    return slice(int(a),int(b))

def quiet(v,w,c,g):
    return 0<=v<.05 and 0<=w<.03 and c==0 and 9.5<=g<=10.1
def matrix(rx,ry):
    x,y=np.radians([rx,ry])
    c,d=np.cos([x,y]);s,t=np.sin([x,y])
    return np.array([[d,s*t,c*t],[0,c,-s],[-t,s*d,c*d]])

def in_sensor(x,m):
    if np.array_equal(m,np.eye(3)):return x.copy()
    from s2r_transfer.gravity import rotate
    s=x.copy()
    s[:,[4,5,6,3]]=rotate(x[:,[4,5,6,3]],m)
    s[:,7:10]=x[:,7:10]@m
    return s

def cycle(cmd):
    from s2r_contact.policy_closed import cycle as schedule
    if cmd.ndim!=2 or cmd.shape[1]!=3 or not np.isfinite(cmd).all():
        raise ValueError('SE2')
    return schedule(cmd)
