"""Secondary diagnostics. Keep camera intervals and their sample count fixed."""
import numpy as np
from .sight import EVENTS,CAMS,MS,intervals,angle,summarize
from collections import defaultdict

def decompose(a,b):
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2 or not np.isfinite([a,b]).all():raise ValueError('paired samples')
    ma,mb=np.mean(a),np.mean(b)
    aa,bb=a-ma,b-mb
    sa,sb=a.std(),b.std()
    cov=(aa*bb).mean()
    bias2=(ma-mb)**2
    spread2=(sa-sb)**2
    shape2=max(2*(sa*sb-cov),0.)
    mse=((a-b)**2).mean()
    if abs(bias2+spread2+shape2-mse)>1.e-12:raise ValueError('identity')
    return dict(n=len(a),obs_std=sa,sim_std=sb,corr=cov/(sa*sb) if sa*sb>0 else None,
                bias2=bias2,spread2=spread2,shape2=shape2,mse=mse)

def components(rows,images):
    detail=[]
    pooled=defaultdict(list)
    for k in EVENTS:
        for cam in CAMS:
            idx=np.array([i for i,r in enumerate(rows) if r['clip']==k and r['camera']==cam])
            for name,obs in [('image',np.array([rows[i]['rate'] for i in idx])),('gyro',images[11][idx])]:
                for arm in ('sim0','sim2','sim5.5'):
                    pred=images[arm][idx]
                    for j,axis in enumerate('xyz'):
                        v=decompose(obs[:,j],pred[:,j])
                        detail.append(dict(clip=k,camera=cam,reference=name,arm=arm,axis=axis,**v))
                        for group in (('xy' if j<2 else 'z'),'xyz'):
                            pooled[EVENTS[k][0],name,arm,group].append(v)
    groups=[]
    for (capture,name,arm,axes),parts in pooled.items():
        n=sum(v['n'] for v in parts)
        values={k:sum(v[k]*v['n'] for v in parts)/n for k in ('mse','bias2','spread2','shape2')}
        groups.append(dict(capture=capture,reference=name,arm=arm,axes=axes,axis_samples=n,
             obs_std_rms=np.sqrt(sum(v['obs_std']**2*v['n'] for v in parts)/n),
             sim_std_rms=np.sqrt(sum(v['sim_std']**2*v['n'] for v in parts)/n),**values,
             shape_fraction=values['shape2']/values['mse']))
    return detail,groups

def bands(k,rows,t,gyro):
    a,b,t,w=intervals(k,rows,t,gyro)
    return {d:angle(t,w,a+d*MS,b+d*MS)*1.e9/(b-a)[:,None] for d in range(6,16)}

def robustness(rows,images,simulations):
    result=[]
    for group in ('C','D',*EVENTS):
        select=np.array([(r['clip'] if group in EVENTS else EVENTS[r['clip']][0])==group for r in rows])
        for p in ('all','start','cruise','stop'):
            use=select&np.array([p=='all' or p==r['phase'] for r in rows])
            for d in range(6,16):
                for label,a in [('image',np.array([r['rate'] for r in rows])),('gyro',images[d])]:
                    values={}
                    for arm in simulations:
                        b=simulations[arm][d]
                        if d==11:np.testing.assert_array_equal(images[arm],b)
                        match=summarize(group,'both',a[use],b[use])
                        for key in ('xyz_rmse','z_rmse','xy_rmse'):values[arm+'_'+key]=match[key]
                    result.append(dict(clip=group,phase=p,ms=d,reference=label,n=int(use.sum()),**values))
    return result
