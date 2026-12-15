import numpy as np
FIT=('原地左旋_001','原地右旋_001')
LEVELS=(0,-1,1,-2,2,-4,4,-6,6,-8,8,-10,10)
FIELDS=('start_w','stop_w','start_deg','stop_deg','whole_w','whole_deg')
MS=1_000_000

def stretch(tensor,pct,mode='both'):
    """Preserve mass and CoM. Apply a rigid-body second-moment congruence."""
    if (tensor.shape!=(3,3) or not np.isfinite(tensor).all() or not np.allclose(tensor,tensor.T)
        or mode not in ('both','long') or pct not in LEVELS):raise ValueError('tensor or grid')
    second=.5*tensor.trace()*np.eye(3)-tensor
    if np.linalg.eigvalsh(second).min()<=0:raise ValueError('inertia triangle')
    factor=1.+pct*.01
    if mode=='both':scale=np.sqrt([factor,factor,1.])
    else:scale=np.sqrt([1+(factor-1)*tensor[2,2]/second[0,0],1.,1.])
    new=second*scale[:,None]*scale[None,:]
    if not np.isfinite(new).all() or np.linalg.eigvalsh(new).min()<=0:raise ValueError('moment')
    return new.trace()*np.eye(3)-new

def rank(rows):
    table={(x['clip'],x['pct']):x for x in rows}
    if len(rows)!=len(table) or set(table)!={(c,p) for c in FIT for p in LEVELS}:raise ValueError('split')
    out=[]
    for p in LEVELS:
        points=[]
        for clip in FIT:
            a=np.array([table[clip,p][k] for k in FIELDS])
            b=np.array([table[clip,0][k] for k in FIELDS])
            if not np.isfinite([a,b]).all() or np.any(a<0) or np.any(b<=0):raise ValueError('scores')
            points.append(a/b)
        out.append(dict(pct=p,score=float(np.mean(points)),left=np.mean(points[0]),right=np.mean(points[1]),
                        **dict(zip(FIELDS,np.mean(points,0)))))
    return sorted(out,key=lambda x:(x['score'],abs(x['pct']),x['pct']))

def detect(t,v,event,sign,key):
    if (len(t)!=len(v) or t[0]>=event or t[-1]<event or np.any(np.diff(t)<=0) or
        np.any(np.diff(t)>10*MS) or not np.isfinite(v).all() or sign not in (1,-1)):raise ValueError('edge support')
    n=5 if key=='rest' else 3
    mask={'on':sign*v>.4,'off':abs(v)<.4,'rest':abs(v)<.1}[key]&(t>=event)
    if len(mask)<n:return None
    hit=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,int),'valid')==n)
    if not len(hit):return None
    i=hit[0]
    return tuple((t[j]-event)/MS for j in (i-1,i,i+n-1))
