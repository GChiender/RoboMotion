"""Sensitivity of a rear-camera ray to substituting a simulated timestamp for the measured one."""
import numpy as np
from .intrinsic_math import CENTER,predict


def matched(rear,front):
    return [(i,rear[i],front[i]) for i in sorted(set(rear)&set(front))]


def rotation(rear,front,integral,assumed):
    """Integrate from the assumed to the recorded rear stamp relative to the same front stamp."""
    if (rear.shape!=front.shape or rear.ndim!=1 or not np.isfinite([rear,front]).all()
            or not np.isfinite(assumed)):raise ValueError('invalid time')
    a=front+assumed+11.
    b=rear+11.
    out=np.zeros((len(a),3))
    for keep,x,y,sign in ((a<b,a,b,1.),(a>b,b,a,-1.)):
        if keep.any():out[keep]=sign*integral(x[keep],y[keep])
    return out


def shifts(data,models):
    f,k=models['video0','clock'][:2]
    samples=[]
    for event in dict.fromkeys(q['event'] for q in data):
        r,s=[next(q for q in data if q['event']==event and q['cam']==c)
             for c in ('video0','video2')]
        if not np.array_equal(r['g'],s['g']):raise ValueError('IMU timebase')
        ids,rear,front=map(np.asarray,zip(*matched(*(dict(zip(z['seq'],z['t'])) for z in (r,s)))))
        angles=rotation(rear,front,r['integral'],-4.)
        xy=predict(np.tile(CENTER,(len(ids),1)),angles,'video0',f,k,[0.,0.,0.])
        samples.append((event,np.column_stack([rear-front,np.degrees(angles[:,2]),
                                             np.linalg.norm(xy-CENTER,axis=1)*.15])))
    lines=[]
    for group in [v[0] for v in samples]+['C']:
        gap,yaw,pixel=np.vstack([x for k,x in samples if k.startswith(group)]).T
        lines.append(dict(group=group,same_seq=len(gap),median_skew_ms=np.median(gap),
            median_abs_drift_ms=np.median(abs(gap+4)),median_abs_z_deg=np.median(abs(yaw)),
            p95_abs_z_deg=np.percentile(abs(yaw),95),median_shift_96px=np.median(pixel),
            p95_shift_96px=np.percentile(pixel,95),max_shift_96px=pixel.max(),
            over_half_px=int((pixel>.5).sum())))
    return lines
