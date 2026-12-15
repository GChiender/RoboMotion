"""Relative yaw and low-rate evidence. No motion or transport interface."""
from dataclasses import dataclass
import cv2
import numpy as np
from s2r_horizon.optic import center
from s2r_initial.optic import shift
MS=1000000
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


class Low:
    def __init__(self):self.since=None
    def step(self,stamps,ends,rates,consistent):
        if (not consistent or len(rates)!=2 or not np.isfinite(rates).all() or
                max(abs(x) for x in rates)>.05 or any(not 0<b-a<=150*MS for a,b in zip(stamps,ends))):
            self.since=None
            return False
        if self.since is None:self.since=list(stamps)
        return min(b-a for b,a in zip(ends,self.since))>=500*MS


@dataclass(frozen=True)
class Pair:
    seq:int
    stamp:tuple
    arrival:tuple
    margin:tuple
    frames:tuple
    @property
    def ready(self):return max(self.arrival)


def look(a,b,prior=None):
    if a.shape!=(360,640) or b.shape!=a.shape or np.array_equal(a,b):return None,0
    allow_fallback=prior is None
    if prior is None:
        seed,n=shift(cv2.resize(a,(320,180),interpolation=cv2.INTER_AREA),
                     cv2.resize(b,(320,180),interpolation=cv2.INTER_AREA))
        if n<3:return None,n
        prior=seed*2
    p=np.mgrid[16:625:12,16:345:12].reshape(2,-1).T.astype(np.float32).reshape(-1,1,2).copy()
    if p is None or len(p)<18:return None,0
    args=dict(winSize=(19,19),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
              criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.02))
    q,ok,err=cv2.calcOpticalFlowPyrLK(a,b,p,p+np.float32([prior,0]),**args)
    back,good,err2=cv2.calcOpticalFlowPyrLK(b,a,q,p.copy(),**args)
    x=p[:,0,:];y=q[:,0,:]
    support=(ok&good).ravel().astype(bool)&(err.ravel()<20)&(err2.ravel()<20)&(
        np.linalg.norm(back[:,0,:]-x,axis=1)<.8)
    pos=((x+y)/2.-[319.5,179.5])/160.
    d=y-x
    use=support&(abs(pos[:,0])<1.45)&(abs(pos[:,1])<.88)&(abs(d[:,1])<36)&(abs(d[:,0]-prior)<30)
    value,n,valid=center(pos[use],d[use,0])
    if not valid and allow_fallback and abs(prior)>=24:
        x,y=(cv2.resize(im,(320,180),interpolation=cv2.INTER_AREA) for im in (a,b))
        px,num=shift(x,y)
        rev,back=shift(y,x)
        if min(num,back)>=6 and abs(px+rev)<=3:
            return .90*(px-rev),-min(num,back)
    return (value if valid else None),n


def anchor(raw,progress,offset):
    if any(v is None or not np.isfinite(v) for v in raw):return 'weak',offset
    angle=np.array(raw)+360*round(progress/360)
    if abs(angle[0]-angle[1])>1:return 'inconsistent',offset
    if max(abs(angle-progress))>5:return 'ambiguous',offset
    return 'accepted',float(angle.mean()-progress)


class Observer:
    def __init__(self,scale,matcher=look):
        self.matcher=matcher
        if len(scale)!=2 or not np.isfinite(scale).all() or min(scale)<=0:raise ValueError('scale')
        self.scale=np.array(scale)
        self.prev=None
        self.reset()

    def reset(self):
        self.start=None
        self.active=False
        self.low=Low()
        self.total=0.
        self.offset=0.
        self.prev=None

    def expire(self,now):
        if self.prev is not None and now-self.prev.ready>150*MS:
            self.reset()
            return True
        return False

    def push(self,r):
        before=self.prev
        report=dict(seq=r.seq,t0=r.stamp[0],t2=r.stamp[1],rx0=r.arrival[0],rx2=r.arrival[1],rx=r.ready,
            state='first',n0=0,n2=0,fallback0=0,fallback2=0,p0=None,p2=None,da=None,speed=None,rate0=None,rate2=None,
            consistent=0,origin=None,accum=None,heading=None,fix='none',shift=0.,a0=None,a2=None,
            low=0,held=0,trigger=0)
        if min(r.margin)<0 or abs(r.stamp[0]-r.stamp[1])+sum(r.margin)>10*MS:
            self.reset();report['state']='skew';return report
        if not before:
            self.prev=r
            return report
        dt=np.array(r.stamp,dtype=np.int64)-np.array(before.stamp,dtype=np.int64)
        def lost(kind):
            self.reset()
            self.prev=r
            report['state']=kind
            return report
        if (r.seq!=before.seq+1 or min(dt)<=0 or max(dt)>150*MS or not 0<r.ready-before.ready<=150*MS
            or any(a<=b for a,b in zip(r.arrival,before.arrival))):return lost('gap')
        data=[self.matcher(x,y) for x,y in zip(before.frames,r.frames)]
        v=[z[0] for z in data]
        report.update(n0=abs(data[0][1]),n2=abs(data[1][1]),fallback0=int(data[0][1]<0),fallback2=int(data[1][1]<0),p0=v[0],p2=v[1])
        if None in v:return lost('invalid')
        deg=np.array(v)/self.scale
        rates=deg*1.e9/dt
        ok=abs(deg[0]-deg[1])<=1.
        speed=float(rates.mean())
        quiet=self.low.step(before.stamp,r.stamp,np.deg2rad(rates),ok)
        report.update(state='observed',consistent=int(ok),low=int(quiet),speed=speed,da=float(deg.mean()),
                      rate0=float(rates[0]),rate2=float(rates[1]))
        if not self.active and abs(speed)>=8. and ok:
            self.active=True
            self.start=before
            self.total=0.
            self.offset=0.
            report['trigger']=1
        if self.active:
            self.total+=float(deg.mean())
            k=round(self.total/360)
            residual=self.total-360*k
            if k and abs(residual)<=15 and ok:
                direct=[self.matcher(x,y,float(scale)*residual)[0] for x,y,scale in zip(self.start.frames,r.frames,self.scale)]
                measured=[u/g if u is not None else None for u,g in zip(direct,self.scale)]
                report['a0'],report['a2']=measured
                report['fix'],self.offset=anchor(measured,self.total,self.offset)
            report.update(origin=self.start.seq,accum=self.total,heading=self.total+self.offset,
                          shift=self.offset,held=int(quiet))
            if quiet:
                self.active=False
                self.start=None
        self.prev=r
        return report


def cheap(a,b,prior=None):
    if a.shape!=(360,640) or b.shape!=a.shape or np.array_equal(a,b):return None,0
    x,y=(cv2.resize(z,(320,180),interpolation=cv2.INTER_AREA) for z in (a,b))
    dx,n=shift(x,y)
    if prior is None:return (dx if n>=3 else None),n
    rev,m=shift(y,x)
    return ((dx-rev)*.5 if min(n,m)>=6 and abs(dx+rev)<=3 else None),min(n,m)
