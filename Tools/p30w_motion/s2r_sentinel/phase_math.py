"""Relative effort timing diagnostics. Millisecond coordinates, no actuation."""
import numpy as np

EPS=1e-10

def require(ok,why):
    if not ok:
        raise ValueError(why)

def validate(t,left,right):
    dt=np.diff(t)
    require(np.all((dt>0)&(dt<=4)) and t[0]<=left<right<=t[-1],"timestamp support")

def sample(t,x,q):
    i=np.clip(t.searchsorted(q),1,len(t)-1)
    u=((q-t[i-1])/(t[i]-t[i-1]))[:,None]
    return x[i-1]+u*(x[i]-x[i-1])

def error(t,x,y,delta,lo,hi):
    """Exact RMS on a common interval of piecewise linear signals x(t), y(t+delta)."""
    validate(t,min(lo,lo+delta),max(hi,hi+delta))
    require(lo<hi and x.shape==y.shape and len(t)==len(x) and np.isfinite(x).all()
            and np.isfinite(y).all(),"prefix")
    q=np.unique(np.r_[lo,t[(t>lo)&(t<hi)],t[(t>lo+delta)&(t<hi+delta)]-delta,hi])
    d=sample(t,x,q)-sample(t,y,q+delta)
    l,r=d[:-1],d[1:]
    return np.sqrt(np.diff(q)@(l*l+l*r+r*r)/(3*(hi-lo)))

def offset(grid,rows):
    a=np.asarray(rows)
    require(a.ndim==2 and a.shape[1]==len(grid) and len(a) and np.isfinite(a).all(),"scores")
    return min(zip(a.mean(axis=0),map(abs,grid),grid))[2]

def inverse(low,high,contact):
    """Invert low-max(.95u,1.05u) <= contact <= high-min(.95u,1.05u)."""
    l,h=low-contact,high-contact
    return l/(1.05 if l>0 else .95), h/(.95 if h>0 else 1.05)

def curve(t,x,limit):
    """Mean effort over shifted [50,80]. Derivative is the difference at the endpoints."""
    validate(t,50-limit,80+limit)
    require(t.shape==x.shape and np.isfinite(x).all(),"effort")
    cuts=np.r_[t-50,t-80]
    cuts=np.unique(np.r_[-limit,cuts[np.abs(cuts)<limit],limit])
    dx=(np.interp(80+cuts,t,x)-np.interp(50+cuts,t,x))/30
    q=np.r_[50-limit,t[(t>50-limit)&(t<80-limit)],80-limit]
    y=np.interp(q,t,x)
    value=np.diff(q)@(y[:-1]+y[1:])/60
    pieces=[]
    for i,(l,h) in enumerate(zip(cuts,cuts[1:])):
        a=(dx[i+1]-dx[i])/(2*(h-l))
        b=dx[i]-2*a*l
        pieces.append((l,h,a,b,value-l*(a*l+b)))
        value+=(h-l)*(dx[i]+dx[i+1])/2
    return pieces

def extrema(pieces):
    values=[]
    for l,h,a,b,c in pieces:
        points=[l,h]
        if a and l < -b/(2*a) < h:
            points.append(-b/(2*a))
        values.extend((a*x+b)*x+c for x in points)
    return min(values),max(values)

def roots(a,b,c):
    if abs(a)<1e-15:
        return [] if not b else [-c/b]
    disc=b*b-4*a*c
    if disc<0:return []
    q=-.5*(b+np.copysign(np.sqrt(disc),b))
    return [q/a,c/q] if q else [0.]

def solve(pieces,lo,hi):
    """Closed interval preimage, including zero-width touch points."""
    result=[]
    for l,h,a,b,c in pieces:
        pts=[l,h]
        for y in (lo,hi):
            pts.extend(x for x in roots(a,b,c-y) if l<x<h)
        pts=sorted(pts)
        for i,x in enumerate(pts):
            end=pts[min(i+1,len(pts)-1)]
            for u,v in ((x,x),(x,end)):
                mid=(u+v)/2
                if lo-EPS<=(a*mid+b)*mid+c<=hi+EPS:
                    if result and result[-1][1]+EPS>=u:
                        result[-1]=(result[-1][0],v)
                    else:
                        result.append((u,v))
    return result

def joint(left,right):
    return [(max(l,u),min(h,v)) for l,h in left for u,v in right if max(l,u)<=min(h,v)]


def observation(t,clock,delay):
    require(delay>=0 and clock[-1]<0 and t[-1]<0,"causal")
    ids=clock.searchsorted(t-delay,'right')-1
    require(ids.min()>=0 and np.all(t-delay-clock[ids]<=4),"command coverage")
    return ids

def lock(grid,rows,dev):
    require(set(rows)==set(dev) and len(rows)==len(dev),"development keys")
    values=np.array([rows[k] for k in dev])
    require(values.ndim==3 and values.shape[2]==len(grid),"coverage")
    return [offset(grid,a) for a in values.transpose(1,0,2)]
