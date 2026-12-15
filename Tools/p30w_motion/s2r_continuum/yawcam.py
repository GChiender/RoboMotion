"""Unknown translation with nonnegative scene depth for each ray. All scores in degrees."""
import numpy as np

def unit_check(a):
    if (a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.all(np.abs(np.linalg.norm(a,axis=1)-1)<1.e-8)):
        raise ValueError('invalid unit rays')

def residuals(a,b,t):
    """Closest bearing to b in cone(a,t). t is the apparent scene translation."""
    for x in (a,b,t):unit_check(x)
    if a.shape!=b.shape:raise ValueError('shape')
    c=t@a.T
    s=(a*b).sum(axis=1)[None,:]
    u=t@b.T
    det=1-c*c
    alpha=s-c*u
    beta=u-c*s
    inside=(alpha>=0)&(beta>=0)&(det>1.e-12)
    dot2=(s*alpha+u*beta)/np.maximum(det,1.e-12)
    best=np.where(inside,np.sqrt(np.maximum(dot2,0)),np.maximum(u,s))
    return np.degrees(np.arccos(np.clip(best,-1.,1.)))


def sphere():
    ix=np.arange(256)
    z=2*(ix+.5)/len(ix)-1
    r=np.sqrt(1-z*z)
    phi=np.pi*(3-np.sqrt(5))*ix
    return np.vstack([np.eye(3),-np.eye(3),np.stack([r*np.cos(phi),r*np.sin(phi),z],1)])
SPHERE=sphere()

def cells_median(mat,cells):
    """Rows = hypotheses, columns = points. Each occupied cell has the same weight."""
    unique,inv=np.unique(cells,return_inverse=True)
    # At most three points per grid cell, so compute medians in a padded matrix.
    idx=np.argsort(inv,kind='stable')
    starts,counts=np.unique(inv[idx],return_index=True,return_counts=True)[1:]
    if counts.max()>3:raise ValueError('cell cap')
    p=mat[:,idx[starts]]
    q=mat[:,idx[starts+np.minimum(1,counts-1)]]
    r=mat[:,idx[starts+counts-1]]
    med=np.where(counts<=2,.5*(p+r),np.maximum(np.minimum(p,q),np.minimum(r,np.maximum(p,q))))
    return np.median(med,axis=1)

def fit(a,b,cells):
    # Fit one apparent translation direction, without sharing held-out matches.
    n=np.cross(a,b)
    seed=np.linalg.eigh(n.T@n)[1][:,0]
    dirs=np.vstack([SPHERE,seed,-seed])
    best=dirs[np.argmin(cells_median(residuals(a,b,dirs),cells))]
    for angle in (.12,.03,.0075):
        trial=np.vstack([best,best+angle*SPHERE[6::4]])
        trial/=np.linalg.norm(trial,axis=1)[:,None]
        best=trial[np.argmin(cells_median(residuals(a,b,trial),cells))]
    return best

def score(a,b,cells):
    if not (len(cells)==len(a)==len(b) and cells.ndim==1 and len(a)>=18 and np.all((cells>=0)&(cells<48))):
        raise ValueError('points')
    mask=((cells%8+cells//8)%2)==0
    for take in (mask,~mask):
        if take.sum()<8 or len(np.unique(cells[take]))<6:raise ValueError('distribution')
    per=np.zeros((1,len(a)))
    for take in (mask,~mask):
        direction=fit(a[take],b[take],cells[take])
        per[:,~take]=residuals(a[~take],b[~take],direction[None,:])
    return float(cells_median(per,cells)[0])

def segment(t,x,a,b,limit):
    if (not t[0]<=a<b<=t[-1] or len(t)!=len(x) or not np.all(np.diff(t)>0)):
        raise ValueError('time bounds')
    i=t.searchsorted(a,'right')-1
    j=t.searchsorted(b)
    u=t[i:j+1]-a
    if np.max(np.diff(u))>limit or not np.isfinite(x[i:j+1]).all():raise ValueError('coverage')
    xp=np.r_[0,u[1:-1],b-a]
    return np.column_stack([np.interp(xp,u,y) for y in x[i:j+1].T])

def windows(t):
    if not np.all(np.diff(t)>0):raise ValueError('order')
    j=int(np.searchsorted(t,0))
    if j<1 or j+3>=len(t):raise ValueError('insufficient images')
    return [(j-1,k) for k in range(j,j+4)]+[(j,j+2),(j,j+3)]


def delta(a,b):
    v=np.degrees(np.arctan2(b[1,0],b[0,0])-np.arctan2(a[1,0],a[0,0]))
    return (v+180.)%360.-180.

def hypotheses(r0,r1,s0,s1):
    for r in (r0,r1,s0,s1):
        if r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),rtol=0,atol=1e-8) or np.linalg.det(r)<0:
            raise ValueError('rotation')
    diff=np.radians(delta(s0,s1)-delta(r0,r1))
    c,s=np.cos(diff),np.sin(diff)
    z=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    return {'real':r0.T@r1,'sim':s0.T@s1,'yaw':r0.T@z@r1}

def integral(t,x,a,b,limit):
    y=segment(t,x,a,b,limit)
    ticks=np.r_[a,t[(t>a)&(t<b)],b]
    return np.diff(ticks)@(.5e-9*(y[1:]+y[:-1]))
