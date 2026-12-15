"""Counterfactual integrated external wrench envelopes for one simulated contact trace."""
import sys,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import contact_force as f

def bound(k,A,lower,upper):
    """Bound the maximum of k@x with A@x=0 and lower<=x<=upper, certify by its box dual."""
    k,A,lower,upper=map(np.asarray,(k,A,lower,upper))
    if (k.ndim!=1 or k.shape!=lower.shape or k.shape!=upper.shape or A.ndim!=2 or A.shape[1]!=len(k)
        or (lower>1e-9).any() or (upper< -1e-9).any() or not np.isfinite(A).all() or not np.isfinite([k,lower,upper]).all()):
        raise ValueError('invalid LP')
    lo,hi=np.minimum(lower,0.),np.maximum(upper,0.)
    scale=np.maximum(abs(A).max(1),1.e-12)
    matrix=A/scale[:,None]
    fit=linprog(-k,A_eq=matrix,b_eq=np.zeros(len(A)),bounds=list(zip(lo,hi)),method='highs-ds',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not fit.success:raise ValueError(fit.message)
    x=fit.x
    dual=fit.eqlin.marginals/scale
    reduced=k+A.T@dual
    obj=k@x
    ceil=np.maximum(reduced*lo,reduced*hi).sum()
    if max(abs(A@x).max(),(x-hi).max(),(lo-x).max(),-obj,abs(ceil-obj))>1.e-7:
        raise ValueError('invalid primal or dual certificate')
    return obj,x,dual,ceil-obj

def score(data,ev,j,saved):
    ends=data['ti']
    seconds=float(ends[j]-ends[0])*1.e-9
    ref=np.sum(data['0_measH'][j]-data['0_measH'][0])
    w=data['wire']
    duration=np.clip(seconds-w[:,0]*.0005,0,.0005)
    keep=duration>0
    w=w[keep]
    dt=duration[keep]
    up=w[0,14:17]
    if not (w[:,14:17]==up).all() or abs(np.linalg.norm(up)-1)>1e-9:raise ValueError('axis')
    lever=w[:,2:5]
    traction,lateral=f.directions(w[:,8:11],w[:,5:8])
    real_impulse=w[:,11:14]*dt[:,None]
    normal=real_impulse[:,2]
    capacities=.7*normal
    q=(real_impulse*traction).sum(1)
    orig=(real_impulse*lateral).sum(1)
    radius=f.interval(q,capacities)
    if max(abs(orig)-radius)>1e-9:raise ValueError('unreachable axle')
    normal_yaw=(np.cross(lever,np.c_[normal*0,normal*0,normal])@up).sum()
    full_radius=(capacities*np.linalg.norm(np.cross(up,lever)[:,:2],axis=1)).sum()
    g=f.moments(lever,lateral)
    k=g@up
    M0=(f.moments(lever,real_impulse)@up).sum()
    check=np.clip(seconds-.0005*np.arange(400),0,.0005)@data['0_loads'][:,:,2:].sum((1,2))
    if abs(M0-check)>1e-9:raise ValueError('wrench trace')
    l=-radius-orig;h=radius-orig
    u=np.cross([0,1,0],up);u/=np.linalg.norm(u)
    v=np.cross(up,u)
    A=lateral[:,:2].T
    B=np.vstack([A,g@u,g@v])
    scores=[('disk',normal_yaw-full_radius,normal_yaw+full_radius,0.),
            ('axle',M0+np.minimum(l*k,h*k).sum(),M0+np.maximum(l*k,h*k).sum(),0.)]
    for key,matrix in [('linear',A),('tilt',B)]:
        lo,x,y,a=bound(-k,matrix,l,h)
        hi,xx,yy,b=bound(k,matrix,l,h)
        for side,vec,mult in [('lo',x,y),('hi',xx,yy)]:
            saved[f'{ev}_{j}_{key}_{side}']=vec
            saved[f'{ev}_{j}_{key}_{side}_dual']=mult
        scores.append((key,M0-lo,M0+hi,max(abs(a),abs(b))))
    previous=(-np.inf,np.inf)
    for method,low,high,certificate in scores:
        if max(low-M0,M0-high,previous[0]-low,high-previous[1])>1e-7:raise ValueError('nesting')
        previous=(low,high)
        yield dict(event=ev,ms=seconds*1000,mode=method,n=len(w),load_Ns=normal.sum(),sim=M0,observed=ref,
                   lo=low,hi=high,unexplained=max(0.,low-ref,ref-high),dual_gap=certificate)

def run(out):
    rows=[];proof={}
    for e in range(1,5):
        with np.load(out/f'C{e}.npz')as data:
            for j in (4,12):
                rows.extend(score(data,e,j,proof))
    with (out/'约束.csv').open('x',encoding='utf-8-sig',newline='') as v:
        w=csv.DictWriter(v,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out/'证书.npz').open('xb') as v:np.savez_compressed(v,**proof)
    for r in rows:print(r['event'],round(r['ms']),r['mode'],*(round(r[k],5) for k in ('sim','observed','lo','hi','unexplained')))
    print('Max dual gap',max(r['dual_gap'] for r in rows))
if __name__=='__main__':run(Path(sys.argv[1]))
