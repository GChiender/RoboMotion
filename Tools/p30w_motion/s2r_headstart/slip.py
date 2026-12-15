"""Instantaneous translation hypotheses for the locked historical windows."""
from statistics import mean
import numpy as np
from s2r_isolation.factor import require
from s2r_split.settle import TRAIN,TEST,ABORT,METRICS
MODES=('zero','legacy','mid','edge','low2','flat')


def directions(axis):
    # Cross the axle vector with the upward normal. Signs cancel in the ratio.
    tangent=np.c_[axis[:,1],-axis[:,0],np.zeros(len(axis))]
    norm=np.linalg.norm(tangent,axis=1)
    require(np.all(norm>1.e-8),'vertical axle')
    return tangent/norm[:,None]


def estimate(forward,axis,mid,edge,heights):
    require(axis.shape==mid.shape==edge.shape==(4,3) and forward.shape==(3,) and heights.shape==(4,)
            and all(np.isfinite(x).all() for x in (forward,axis,mid,edge,heights)),'kinematics')
    h=np.array([*forward[:2],0.])
    require(np.linalg.norm(h)>1e-8,'vertical heading')
    h/=np.linalg.norm(h)
    left=np.array([-h[1],h[0],0.])
    r=directions(axis)
    scale=r@h
    require(np.min(abs(scale))>=.5,'weak forward constraint')
    speed=-(edge*r).sum(axis=1)/scale
    middle=-(mid*r).sum(axis=1)/scale
    pair=np.argsort(heights,kind='stable')[:2]
    modes=dict(zero=np.zeros(3),legacy=-np.median(mid,axis=0),
               mid=h*np.median(middle),edge=h*np.median(speed),low2=h*np.mean(speed[pair]),
               flat=-h*np.median(edge@h)-left*np.median(edge@left))
    a,b=np.linalg.svd(r[:,:2],compute_uv=False)
    bound=np.max(np.linalg.norm(edge[:,None,:2]-edge[None,:,:2],axis=-1))/2
    info=dict(s1=a,s2=b,ratio=b/a,weak=int(b/a<.1),rank=int(np.linalg.matrix_rank(r[:,:2])),
              bound=bound,spread=np.ptp(speed),denominator=min(abs(scale)),height_mm=np.ptp(heights)*1000,
              pair='/'.join(('FL','FR','RL','RR')[j] for j in pair))
    return modes,info,speed


def weighted(weights,speed):
    require(weights.shape==speed.shape and np.isfinite(weights).all() and np.isfinite(speed).all()
            and np.all(weights>=0),'load')
    if not weights.any():return None
    return float(np.sqrt(np.average(speed**2,weights=weights)))


def table(rows,keys):
    require(tuple(keys)==TEST or (keys and set(keys)<=set(TRAIN)),'cohort')
    session=keys[0][0]
    cells={(p['key'],p['mode']) for p in rows}
    require(len(cells)==len(rows) and cells=={(k,m) for k in keys for m in MODES},'incomplete matrix')
    for p in rows:
        require(p['session']==session and p['sign_match'] in (0,1) and
                all(np.isfinite(p[k]) and p[k]>=0 for k in (*METRICS,'peak_tilt')),'invalid metric')
    result=[]
    for mode in MODES:
        part=[p for p in rows if p['mode']==mode]
        row=dict(session=session,mode=mode,n=len(part),signs=sum(p['sign_match'] for p in part),
                 peak=max(float(p['peak_tilt']) for p in part),worst=max(float(p['abs_deg']) for p in part),
                 **{k:mean(float(p[k]) for p in part) for k in METRICS})
        if not result:
            baseline=row
            require(min(row[k] for k in METRICS)>0,'empty reference')
        ratios=[row[k]/baseline[k] for k in METRICS]
        row.update(score=mean(ratios),worst_ratio=max(ratios),
                   admitted=row['peak']<=15. and row['signs']>=baseline['signs'] and max(ratios)<=1.1)
        result.append(row)
    return result


def choose(rows,omitted=()):
    require(tuple(omitted)==ABORT or (len(omitted)<=1 and set(omitted)<=set(TRAIN)),'omitted groups')
    values=table(rows,tuple(k for k in TRAIN if k not in omitted))
    pick=min(values[2:],key=lambda p:(not p['admitted'],p['score'],p['worst_ratio'],p['worst'],MODES.index(p['mode'])))
    return pick['mode'],values


def decide(fit,baseline,candidate,ratios):
    require(fit['session']=='C' and baseline['session']==candidate['session']=='D' and baseline['mode']=='zero'
            and fit['mode']==candidate['mode'] and fit['mode'] in MODES[2:],'fixed selection')
    require(len(ratios)==16 and np.isfinite(ratios).all() and min(ratios)>=0,'axis scores')
    gates=dict(admit=fit['admitted'],score=fit['score']<1.,peak=candidate['peak']<=15.,
               signs=candidate['signs']>=baseline['signs'],axis=max(ratios)<=1.1,
               worst=candidate['worst']<=baseline['worst'],**{k:candidate[k]<baseline[k] for k in METRICS})
    return dict(accept=all(gates.values()),gates=gates)
