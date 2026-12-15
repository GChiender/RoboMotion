"""Offline turn identification. This module contains no robot transport."""
import numpy as np

DT=.02
K=30
NS=10**9

def clock(t,limit_ms):
    t=np.asarray(t)
    d=np.diff(t)
    if t.ndim!=1 or not len(d) or not np.isfinite(t).all() or np.any(d<=0) or d.max()>limit_ms*1e6:
        raise ValueError("time gap or order")

def yaw(q):
    q=np.asarray(q)
    if q.ndim!=2 or q.shape[1]!=4 or not np.isfinite(q).all() or np.max(np.abs(np.linalg.norm(q,axis=1)-1))>.02:
        raise ValueError("invalid IMU")
    x,y,z,w=q.T
    return np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z))

def history(u):
    """Two signed causal tap sequences. Positive coefficients preserve direction."""
    u=np.asarray(u)
    h=np.lib.stride_tricks.sliding_window_view(np.pad(u,(K-1,0)),K)[:,::-1]
    return np.hstack([np.maximum(h,0),np.minimum(h,0)])

def fit(u,r,angle):
    from scipy.optimize import nnls
    x=history(u)
    a=np.diff(np.eye(K),n=2,axis=0)
    reg=np.kron(np.eye(2),a)
    b=np.eye(K)
    design=np.vstack([x,2*DT*np.cumsum(x,axis=0),np.sqrt(60)*reg,np.sqrt(5)*np.hstack([b,-b])])
    y=np.r_[r,2*angle,np.zeros(len(reg)+K)]
    if not np.isfinite(design).all() or not np.isfinite(y).all() or min(sum(u<0),sum(u>0))<K:
        raise ValueError("both turning directions required")
    return nnls(design,y,maxiter=3000)[0]

def act(error,omega,memory,theta):
    kp,kd,km,deadband=theta
    residual=error-kd*omega-km*memory
    return np.where(np.abs(residual)<=deadband,0.,np.clip(kp*residual,-1.,1.))

def vision_step(row,omega,memory,theta,age_s=0.):
    error=row.get('error_deg')
    conf=row.get('confidence')
    if (not row.get('valid') or error is None or conf is None or
            not np.isfinite([error,conf,age_s,omega,memory]).all() or not 0<conf<=1
            or not 0<=age_s<=.2 or abs(error)>180):
        return 0.
    return float(act(np.radians(error),omega,memory,theta))

def transform(u,anchors):
    u=np.asarray(u)
    if not np.isfinite(u).all() or np.any(np.abs(u)>1.000001) or not np.all((np.asarray(anchors)>0)&(np.asarray(anchors)<.54)):
        raise ValueError('outside model domain')
    x=(0,np.sqrt(.05)/1.3,.18,.54,1)
    return np.interp(u,x,[0,0,anchors[0],.54,1])-np.interp(-u,x,[0,0,anchors[1],.54,1])

def drive_filter(u,scale,half):
    n=max(1,round(half/DT))
    kernel=np.convolve(np.ones(n),np.ones(n))/n**2
    return np.convolve(u,kernel)[:len(u)]*scale

def episodes(seed,count):
    rng=np.random.default_rng(seed)
    goals=np.radians(rng.uniform(30,180,count)*rng.choice([-1.,1.],size=count))
    return np.vstack([goals,rng.uniform(.91,1.09,count),rng.integers(0,3,count),
                      rng.integers(0,2,count),rng.uniform(-.012,.012,count)])

def settled(error,rate):
    return bool(len(error)>=5 and len(rate)>=5 and
                np.all(np.abs(np.asarray(error)[-5:])<=np.radians(5.)) and
                np.all(np.abs(np.asarray(rate)[-5:])<=.05))

def settled20(error,rate):
    """The final 500 ms must pass at every 20 ms sample. Error is in radians."""
    return bool(len(error)==len(rate) and len(rate)>=25
                and np.all(np.abs(np.asarray(error)[-25:])<=np.radians(5.))
                and np.all(np.abs(np.asarray(rate)[-25:])<=.05))

def wrap(a):
    return (a+180)%360-180

def sync_views(left,right):
    """Pair mutual nearest board timestamps within one sweep, ignoring visual scores."""
    if not left or not right:
        return []
    def times(points):
        return np.asarray([row['observed_board_ns'] for _,row in points],dtype=np.int64)
    distance=np.abs(times(left)[:,None]-times(right))
    back=distance.argmin(axis=0)
    pairs=[]
    for i,j in enumerate(distance.argmin(axis=1)):
        if back[j]==i and distance[i,j]<=10_000_000:
            a,l=left[i]
            b,r=right[j]
            pairs.append((wrap(a+.5*wrap(b-a)),l,r))
    return sorted(pairs,key=lambda x:x[0])

class Observer:
    """Consume previous images and the intervening integral measured by the gyroscope."""
    def __init__(self):
        self.estimate=None
        self.hold=False

    def update(self,left,right,delta):
        def valid(r):
            return (r.get('valid') and r.get('error_deg') is not None and
                    np.isfinite(r['error_deg']) and .35<=r.get('confidence',0)<=1)
        if not valid(left) or not valid(right) or not np.isfinite(delta):
            self.estimate=None
            return None
        a,b=left['error_deg'],right['error_deg']
        diff=wrap(b-a)
        if abs(diff)>12:
            self.estimate=None
            return None
        fused=wrap(a+.5*diff)
        if self.estimate is None:
            self.estimate=fused
        mismatch=wrap(fused-self.estimate)
        if abs(mismatch)>15:
            self.estimate=None
            return None
        self.estimate=wrap(self.estimate+.12*mismatch-delta)
        return self.estimate

    def control(self,omega,memory,theta):
        if self.estimate is None:
            self.hold=False
            return 0.
        if abs(self.estimate)>4.2:
            self.hold=False
        elif abs(self.estimate)<2.8 and abs(omega)<.16:
            self.hold=True
        if self.hold:return 0.
        return float(act(np.radians(self.estimate),omega,memory,theta))

def tilt_error(left,right):
    """Angle in degrees between body-frame verticals, both inputs xyzw."""
    def vertical(q):
        yaw(q)  # validates order, dimensions and norms
        x,y,z,w=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
        return np.column_stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
    if left.shape!=right.shape:
        raise ValueError('mismatched samples')
    return np.degrees(np.arccos(np.clip((vertical(left)*vertical(right)).sum(1),-1.,1.)))
