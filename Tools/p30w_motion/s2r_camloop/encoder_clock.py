"""Per-axis velocity and pose consistency. Only two C records set the clocks."""
import numpy as np
from s2r_crossdepth.phase_hub import rotations
from .encoder import angles, shifted, smooth, valid, cumulative, choose, MS, FIT, SHIFTS, Q, V, quant

def channel(clip,axis,t,q,v,imu=False):
    limit=10 if imu else 4
    indexes=[1,2,4,10,20] if imu else [1,5,10,25,50]
    gaps=np.diff(t)
    whole=cumulative(t,v,limit)
    middle=indexes[2]
    eligible=valid(q,middle) if not imu else np.ones((len(q)-middle,3),bool)
    # Same support for every lag and trailing mean. No value from adjacent maneuvers.
    lo,hi=24,len(t)-8
    if hi-lo<=middle:raise ValueError('short record')
    y=q[lo:hi];g=t[lo:hi];dt=1e-9*(g[middle:]-g[:-middle])
    use=eligible[lo:hi-middle]
    delta=y[middle:]-y[:-middle]
    def evaluate(rates):
        x=cumulative(g,rates[lo:hi],limit)
        squared=((delta-(x[middle:]-x[:-middle]))/dt[:,None])**2
        return np.sqrt(np.sum(np.where(use,squared,0.),axis=0)/np.maximum(1,use.sum(axis=0)))
    losses=np.array([evaluate(shifted(t,v,z)) for z in SHIFTS]).T
    filters=np.array([evaluate(smooth(v,n)) for n in (3,5,11)]).T
    rows=[]
    for j,a in enumerate(axis):
        num=int(use[:,j].sum())
        row=dict(clip=clip,axis=a,n=len(t),mean_hz=1e9/gaps.mean(),gap_ms=gaps.max()/MS,use_20ms=num,
                 best_ms=SHIFTS[np.argmin(losses[j])] if num else None,
                 best_rads=losses[j].min() if num else None,
                 zero_rads=losses[j,SHIFTS.index(0)] if num else None)
        for n,score in zip((3,5,11),filters[j]):row[f'mean{n}']=score if num else None
        for lag,score in zip(SHIFTS,losses[j]):row[f'ms{lag}']=score if num else None
        rows.append(row)
    diff=[]
    for n in indexes:
        ok=valid(q,n) if not imu else np.ones((len(t)-n,3),bool)
        delta=q[n:]-q[:-n]
        error=delta-(whole[n:]-whole[:-n])
        dt=1e-9*(t[n:]-t[:-n])
        for j,a in enumerate(axis):
            mask=ok[:,j]
            num=int(mask.sum())
            def rms(x):return float(np.sqrt(np.mean(x[mask]**2))) if num else None
            e=error[:,j]
            bound=Q+.5*dt*V[j] if not imu else None
            diff.append(dict(clip=clip,axis=a,n=n,mean_ms=dt.mean()*1e3,windows=len(dt),valid=num,
                             mrad=rms(e*1e3),rads=rms(e/dt),velocity_rms=rms(delta[:,j]/dt),
                             over_nearest=int(np.sum(mask&(abs(e)>bound))) if not imu and num else None))
    return rows,diff,losses

def diagnose(clip,names,t,q,v,it,imu):
    joint,fd,loss=channel(clip,names,t,q,v)
    rot,ifd,iloss=channel(clip,['imu_x','imu_y','imu_z'],it,angles(rotations(imu[:,[9,6,7,8]])),imu[:,3:6],True)
    def rms(x):return np.sqrt((x*x).mean(0))
    return joint+rot,fd+ifd,dict(legs=rms(loss[:12]),imu=rms(iloss))

def calibrate(train):
    if tuple(train)!=FIT:raise ValueError('training records')
    clocks={k:choose({clip:t['scores'][k] for clip,t in train.items()}) for k in ('legs','imu')}
    ref=next(iter(train.values()))['q'][0,:12]
    origin=ref-quant(ref,Q)
    for row in train.values():
        q,v=row['q'],row['v']
        steps=[np.diff(np.unique(x)).min() for x in q[:,:12].T]
        actual=[abs(x[x!=0]).min() for x in v.T]
        if not (np.allclose(steps,Q,rtol=0,atol=1e-10) and np.array_equal(actual,V)
                and np.allclose(quant(q[:,:12],Q,origin),q[:,:12],rtol=0,atol=1e-10)
                and np.array_equal(quant(v,V),v) and np.all(abs(q[:,12:])>=12.49)):
            raise ValueError('grid or wheel coverage')
    a,b=(row['bias'] for row in train.values())
    if not (np.array_equal(a,b) and np.array_equal(abs(a),V)):raise ValueError('rest status')
    return dict(origin=origin.tolist(),bias=a.tolist(),lag_ms=clocks,leg_step=Q,v_step=V.tolist())
