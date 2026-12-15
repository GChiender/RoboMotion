"""Offline only. Sample the truth at 0.5 ms, hold every quiet-bin decision 20 ms."""
import numpy as np

STEP=.5
def longest(active):
    active=np.asarray(active)
    if active.dtype!=bool or active.ndim!=1:raise ValueError('boolean time series required')
    changes=np.flatnonzero(np.diff(np.r_[False,active,False]))
    return STEP*float(np.max(changes[1::2]-changes[::2],initial=0))

def series(q,c):
    t=STEP*np.arange(len(q))-c['reference']
    if (c['reference']!=c['start']+c['at'] or c['side'] not in [-1,1] or not c['target'] or
        c['distance'] not in (1.4,1.2) or q.ndim!=2 or q.shape[1]!=7 or len(t)<2 or
        t[-1]<1440 or t[0]>-3648 or not np.isfinite(q).all() or
        np.max(abs(np.linalg.norm(q[:,3:],axis=1)-1))>1e-5):raise ValueError('incomplete event or invalid configuration')
    u=c['side']*np.interp(t,[-3648,-1648,0,1440],[-3.,-1.75,-.72,.72])
    x,y,h=c['anchor']
    world=complex(x,y)+(c['distance']+1j*u)*np.exp(1j*h)
    w,a,b,z=q[:,3:].T
    yaw=np.arctan2(2*(w*z+a*b),1-2*(b*b+z*z))
    r=(world-q[:,0]-1j*q[:,1])*np.exp(-1j*yaw)
    live=(t>=-3648)&(t<1440)
    f=r.real;l=r.imag
    # Positive means inside all four sides, not surface clearance.
    depth=1000*np.minimum.reduce([1.90-f,f+.40,.84-abs(l)])
    depth[~live]=-np.inf
    if not np.isfinite(depth[live]).all():raise ValueError('invalid geometry')
    return depth,l

def timings(zone,active):
    if active.dtype!=bool or zone.dtype!=bool or zone.shape!=(len(active)*40+1,) or zone[-1]:
        raise ValueError('different clocks')
    indices=np.flatnonzero(zone)
    if not len(indices):return None,None,None
    start=indices[0]
    motion=np.flatnonzero(active[:(start+39)//40])
    stop=20*int(motion[-1]+1) if len(motion) else 0
    overlap=float(zone[:-1].reshape(-1,40)[active].sum())*STEP
    return stop,STEP*float(start)-stop,overlap

def evidence(depth,side,body,cmd):
    if not (depth.shape==side.shape and np.isfinite(side).all() and
            not np.isnan(depth).any() and not np.isposinf(depth).any() and np.isfinite(depth).any()):
        raise ValueError('measurement')
    m=depth>=0
    interval=np.flatnonzero(m)
    entry=float(interval[0])*STEP if len(interval) else None
    exit_ms=float(interval[-1]+1)*STEP if len(interval) else None
    b,br,bo=timings(m,body)
    c,cr,co=timings(m,cmd)
    through=bool(np.any(m[1:]&m[:-1]&(((side[1:]>0)&(side[:-1]<=0))|((side[1:]<0)&(side[:-1]>=0)))))
    row=dict(entry_raw_ms=entry,last_exit_ms=exit_ms,peak_depth_mm=float(np.max(depth)),cross_mid=int(through),
        raw_window_ms=longest(m),body_stop_ms=b,cmd_stop_ms=c,body_before_ms=br,cmd_before_ms=cr,
        body_overlap_raw_ms=bo,cmd_overlap_raw_ms=co)
    for mm in (10,50,100):
        row['inside%d_ms'%mm]=longest(depth>=mm-1e-9)
    enough=row['inside50_ms']>=200
    row['exposure_ok']=int(enough)
    row['stop_ok']=int(entry is not None and br>=500 and cr>=500 and bo==co==0)
    row['diagnosis']='no_entry' if entry is None else 'late_or_motion' if not row['stop_ok'] else 'brief_or_shallow' if not enough else 'measured'
    return row
