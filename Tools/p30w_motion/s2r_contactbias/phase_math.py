"""Cutoff-only labels and metrics on independently timestamped signals."""
import numpy as np
MS=10**6
from s2r_hipphase.gait_math import grid

def held(t,x,q,maxgap):
    return grid(t,x,q,maxgap)

def offsets(t,start,stop,offset):
    if (offset not in (0,150,300,450) or start>=stop or t.ndim!=1 or t.dtype.kind!='i' or
        not np.all(np.diff(t)>0)):raise ValueError('grid')
    ids=t.searchsorted(np.arange(start+offset*MS,stop,600*MS,dtype='i8'))
    if len(ids) and (ids[0]<24 or ids[-1]>=len(t)):raise ValueError('support')
    return ids[t[ids]+480*MS<stop].tolist()

def phase(x,h):
    if x.shape!=(25,) or not np.isfinite(x).all() or not np.isfinite(h) or h<=0:raise ValueError('phase')
    if (x>=h).all() or (x<=-h).all():return 'sustained'
    def confirmed(v):return np.any(v[:-2]&v[1:-1]&v[2:])
    if confirmed(x>=h) and confirmed(x<=-h):return 'switch'
    return 'unclear'

def contrast(z):return (z[:,1]+z[:,2]-z[:,0]-z[:,3])*.5
def phenotype(z,m,level=5.):
    if (z.shape!=(25,4) or m.shape!=(25,16,6) or not np.isfinite(m).all() or
            not np.isfinite(z).all()):raise ValueError('feature')
    kd=m[:,12:,4]
    if not ((kd==kd[:,:1]).all() and np.isin(kd,[3,5]).all()):raise ValueError('wheel mode')
    diag=contrast(z)
    target=-contrast(m[:,12:,1])*.5
    mode='hold' if np.all(kd==5) else 'walk' if np.all(kd==3) else 'entry'
    height=phase(diag,level);wheel=phase(target,.5)
    return dict(group=height if mode=='walk' else mode,mode=mode,height=height,
            target=wheel,wheel=wheel if mode=='walk' else mode,diag_mm=diag[-1],
            prior_mm=diag[0],target_rad_s=target[-1],prior_rad_s=target[0],
            span_mm=np.ptp(diag),mean_mm=np.mean(abs(diag)),low=int(np.sum(z[-1]-min(z[-1])<=5)))

def rms(v):return float(np.sqrt(np.mean(v**2)))
def energy(x):
    if x.ndim!=2 or x.shape[1]!=4 or not x.size or not np.isfinite(x).all():raise ValueError('hips')
    h=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1.]])*.25
    q=x@h
    fields={label:rms(value) for label,value in zip(('common','left','front','diagonal'),q.T,strict=True)}
    hip=rms(x)
    if not np.isclose(sum(w*w for w in fields.values()),hip**2,rtol=1e-10,atol=1e-16):raise ValueError('projection')
    return dict(hip=hip,**fields)

def segment(t,seed,lo,hi):
    if not 0<=lo<hi<=480:raise ValueError('segment')
    i,j=np.searchsorted(t,[seed+lo*MS+(lo==0),seed+hi*MS])
    if i>=j:raise ValueError('no sample')
    return np.arange(i,j)

def weighted(x):
    if not x or not all(len(v)>0 and np.isfinite(v).all() for v in x.values()):raise ValueError('absent')
    return float(np.sqrt(np.mean([np.mean(np.square(values)) for values in x.values()])))

def paired(x,y):
    common=sorted(set(x)&set(y))
    if not common:return 0,None,None,None
    return (len(common),weighted({k:x[k] for k in common}),weighted({k:y[k] for k in common}),
            sum(int(np.mean(np.square(x[k]))>np.mean(np.square(y[k]))) for k in common))
