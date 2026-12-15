"""Four-hip contrasts in robot order. No input for hardware."""
import numpy as np
B=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)
NAMES=('common','left','front','diag')
def modes(x):
    y=np.asarray(x,dtype=float)
    if y.ndim!=2 or y.shape[1]!=4 or not np.isfinite(y).all():raise ValueError('four finite hips')
    return (y@B)/4
def grid(t,x,q,max_gap):
    t,x,q=map(np.asarray,(t,x,q))
    if not (t.ndim==q.ndim==1 and len(t)==len(x) and len(q) and t.dtype.kind==q.dtype.kind=='i'
            and (np.diff(t)>0).all() and (np.diff(q)>0).all() and max_gap>0):
        raise ValueError('clock')
    i=t.searchsorted(q,'right')-1
    if i[0]<0 or np.any(q-t[i]>max_gap) or np.any(np.diff(t[i[0]:i[-1]+1])>max_gap):
        raise ValueError('stale')
    v=x[i]
    if not np.isfinite(v).all():raise ValueError('bad signal')
    return v

def rises(y,threshold,width=55):
    """Pair a negative excursion to a confirmed positive excursion. No padding."""
    y=np.asarray(y,dtype=float)
    if (width<5 or width%10!=5 or y.ndim!=1 or len(y)<width//5 or
            threshold<=0 or not np.isfinite(threshold) or not np.isfinite(y).all()):
        raise ValueError('window')
    count=width//5
    v=np.convolve(y,np.ones(count)/count,mode='valid')
    armed=False
    edges=[]
    for i,u in enumerate(v):
        if u < -threshold:armed=True
        if u >= threshold and armed:
            last=i
            while v[last-1]>=0:last-=1
            edges.append((last+count//2)*5)
            armed=False
    return np.array(edges,dtype='int64')

def pairs(real,sim):
    """No jump over a cycle and no nearest-neighbour substitution."""
    p=list(zip(real,sim))
    if len(p)<4:return 'short',p
    if abs(int(sim[0])-int(real[0]))>150:return 'initial',p
    for train in (real,sim):
        dt=np.diff(train)
        if np.any((dt<350)|(dt>700)):return 'gap',p
    return ('ok' if len(real)==len(sim) else 'tail'),p

def warped(t,edges):
    """Diagnostic only. Return times into the reference simulation on matched support."""
    t=np.asarray(t,dtype=float)
    r,s=np.asarray(edges,dtype=float).T
    if not (t.ndim==r.ndim==s.ndim==1 and len(t) and np.isfinite(t).all()
            and np.isfinite(r).all() and np.isfinite(s).all() and np.all(np.diff(t)>0)
            and pairs(r,s)[0]=='ok' and t[0]>=r[0] and t[-1]<=r[-1]):
        raise ValueError('support')
    return t+s[0]-r[0],np.interp(t,r,s)
