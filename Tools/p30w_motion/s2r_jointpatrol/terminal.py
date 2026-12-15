"""Independent stop alignment and timestamp checks for virtual P30W episodes."""
import numpy as np


def window(cmd,steps,target=None):
    if (cmd.shape!=(len(steps),3) or steps.ndim!=1 or not np.isfinite(cmd).all()
            or not np.isfinite(steps).all() or not np.equal(steps,np.floor(steps)).all()):
        raise ValueError('command clock')
    zero=np.max(abs(cmd),axis=1)<=1.e-10
    spans=np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape(-1,2)
    hits=[(int(a),int(b)) for a,b in spans if a and
          (b==len(zero) if target is None else steps[a]+1==target)]
    if len(hits)!=1:raise ValueError('ambiguous hold')
    return hits[0]


def drift(yaw,a,b):
    if not (0<=a<b<len(yaw) and yaw.ndim==1 and np.isfinite(yaw[a:b+1]).all()):
        raise ValueError('missing yaw')
    r=np.rad2deg(np.unwrap(yaw[a:b+1]))
    d=r-r[0]
    backwards=d*(-1 if d[-1]>0 else 1)
    return dict(signed_deg=float(d[-1]),peak_deg=float(abs(d).max()),
                reverse_deg=float(np.max(backwards-np.minimum.accumulate(backwards))),
                reverse_ticks=int(np.sum(np.diff(backwards)>1.e-10)),ticks=b-a)


def consumed(tag,index,ms,replies):
    hits=[r for r in replies if r['id']==tag and r['accepted']]
    if not hits:return None
    if len(hits)!=1 or hits[0]['index']!=index or not 0<=hits[0]['ms']-ms<=3000:
        raise ValueError('photo receipt')
    return hits[0]['ms']


def absolute(position,padding,angle,pad):
    values=(position,padding,angle,pad)
    if not np.isfinite(values).all() or min(values)<0:raise ValueError('non-finite or negative bound')
    reasons=[]
    if position+padding>80:reasons.append('position' if position>80 else 'position_pad')
    if angle+pad>5:reasons.append('angle' if angle>5 else 'angle_pad')
    return '+'.join(reasons) or 'ok'


def degrees(x):
    return float(np.rad2deg(np.arctan2(np.sin(x),np.cos(x))))


def relative(anchor,measured,first_pad,pad):
    if not np.isfinite([anchor,measured,first_pad,pad]).all() or min(first_pad,pad)<0:
        raise ValueError('invalid relative measurement')
    change=degrees(measured-anchor)
    return dict(change_deg=change,bound_deg=abs(change)+first_pad+pad)
