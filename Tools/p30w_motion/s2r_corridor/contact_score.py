"""Posterior geometry and paired uncertainty. No rollout code depends on these labels."""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
from s2r_dispatch.initial import block_weights
from . import contact_run as c
from s2r_traction.speed import wheel_observer,geom
from .contact import near,mount
from .contact_angles import GRID
from s2r_drift.torque_run import RMS

def velocity(aux):
    return aux[...,1:]/np.maximum(aux[...,0:1],1e-12)

def minimum(p,r,mask):
    low=np.full(len(p),-np.inf)
    for i,j in combinations(range(4),2):
        use=mask[:,i]&mask[:,j]
        v=np.linalg.norm(p[:,i,:2]-p[:,j,:2],axis=1)
        low[use]=np.maximum(low[use],np.maximum(0.,(v-r[:,i]-r[:,j])*.5)[use])
    return np.where(np.isfinite(low),low,np.nan)

def measure(m,p,t,R):
    q=p['t'].searchsorted(t)
    s=p['tu'].searchsorted(t,'right')-1
    c.require((p['t'][q]==t).all() and s.min()>=0 and max(t-p['tu'][s])<=10_000_000,'time')
    im=np.stack([mount(a,R) for a in p['imu'][s]])
    return wheel_observer(m,p['state'][q,:,0],p['state'][q,:,1],im[:,[9,6,7,8]],im[:,3:6])

def summaries(name,signal,kin,mask,actual=None,force=None):
    b=minimum(kin['kin'],kin['allowance'],mask)
    valid=np.isfinite(b)
    row=dict(name=name,rule=signal,total=len(b),n=valid.sum(),over50=sum(b>.05),
             p50=np.nanmedian(b)if valid.any() else '',p95=np.nanpercentile(b,95)if valid.any()else '',
             false_support='',violations='',false50='',true50='',missed50='')
    if actual is not None:
        active=force>=35
        s=(np.linalg.norm(actual,axis=-1)*active*mask).max(1)
        row.update(false_support=sum(valid&(mask&~active).any(1)),violations=sum(b>s+1e-8),
                   false50=sum((b>.05)&(s<=.05)),true50=sum(valid&(s>.05)),missed50=sum((s>.05)&(b<=.05)))
    return row

def paired(model,group,names,v,mask,weights,records):
    count=mask.sum(1)
    if not count.sum():return
    e=(np.square(v)*mask[:,None,:]).sum(2)
    nx=weights@count
    use=nx>0
    b=np.sqrt((weights[use]@e)/nx[use,None])
    rm=np.sqrt(e.sum(0)/count.sum())
    for i,n in enumerate(names):
        l,h=np.percentile(b[:,0]-b[:,i],[2.5,97.5]) if (count>0).sum()>=10 else ('','')
        records.append(dict(source=model,stratum=group,model=n,n=count.sum(),windows=(count>0).sum(),
                            rmse=rm[i],gain=rm[0]-rm[i],lo=l,hi=h))

def run(src,out):
    stats=[];friction=[];bands=[];axes=[];events=[]
    m=c.body.model([1.,.015,.05,.45,5.5],'sr9')[0].model
    for stage in ('开发','复验'):
        dest=out/stage
        index=c.read(dest/'轨迹.csv')
        for n,z in c.gather(dest):
            other=dict(c.gather(out/'角度拆分'/stage))[n]
            names=c.NAMES+list(GRID)[1:-1]
            get=lambda k:np.concatenate([z[k],other[k][:,1:-1]],axis=1)
            err,leg,gyro=c.base.errors(dict(z,sim=get('sim')),'sim')
            V=err[:,:,0]
            entries=[r for r in index if r['source']==n]
            weights=block_weights([int(r['n'])for r in entries])
            valid=z['step']>=0
            g,a,b=z['proxy'].transpose(1,0,2)
            high=near(g,a,b)
            support=(g<.015)&(a>=85)&(b>=85)
            for mask,group in ((np.ones_like(g,bool),'all'),(high,'near'),(support&~high,'bottom'),
                               (~support&valid[:,None],'other'),(~valid[:,None]&np.ones_like(support),'missing')):
                paired(n,group,names,V,mask,weights,bands)
            axis=[]
            kin=[]
            sg=[]
            offset=0
            for entry in entries:
                tag=entry['segment']
                p=c.body.load(src,tag)
                with np.load(dest/entry['file'])as f:
                    order=[list(f['axes']).index(u)for u in geom.NAMES]
                    t=f['proxy_ns'][f['step']>=0]
                    raw=measure(m,p,t,p['R'])
                    kin.append(raw)
                    np.testing.assert_allclose(raw['gap'][:,c.PERM],f['proxy'][f['step']>=0,0],atol=2e-7)
                    np.testing.assert_array_equal(p['state'][p['t'].searchsorted(t)][:,[3,11,7,15],1],
                                                  f['truth'][f['step']>=0,0,12:,1])
                    ix=slice(offset,offset+len(f['start']))
                    offset=ix.stop
                    for j,name in enumerate(names):
                        for h in [0,4,9]:
                            y=err[ix,j,h]
                            axes.append(dict(segment=tag,model=name,ms=20*(1+h),n=len(y),w=RMS(y),
                                      **dict(zip(('FL','FR','RL','RR'),np.sqrt((y*y).mean(0)))),
                                      q=RMS(leg[ix,j,h]),gyro=RMS(gyro[ix,j,h])))
            real={k:np.concatenate([p[k]for p in kin])[:,c.PERM] for k in ('kin','allowance','gap')}
            for label,mask in [('high',support[valid]),('bottom',support[valid]&~high[valid]),('gap10',real['gap']<.010)]:
                friction.append(summaries(n,'real_'+label,real,mask))
            aux=get('aux')
            frame=get('frame')
            for j,name in enumerate(names):
                f=aux[:,j,:,0]
                slip=velocity(aux[:,j])
                norm=np.linalg.norm(slip,axis=2)
                active=(f>=35.)
                off=high&(f<1)
                on=high&active
                sc=V[:,j]
                stats.append(dict(source=n,model=name,windows=len(f),missing=sum(~valid),high=high.sum(),
                    sse=(sc[high]**2).sum()/(sc**2).sum(),off=off.sum(),on=on.sum(),firm=(high&(f>=85)).sum(),
                    rmse_off=RMS(sc[off])if off.any()else '',rmse_on=RMS(sc[on])if on.any()else '',
                    near_slip50=(on&(norm>.05)).sum(),slip_p50=np.median(norm[on]),slip_p95=np.percentile(norm[on],95),
                    low_active=((g>=.015)&(a<85)&(b<85)&active).sum()))
                if name not in ('fit1','mount','r2p1'):continue
                d=frame[valid,j]
                sync=wheel_observer(m,d[:,10:26][:,order],d[:,26:42][:,order],d[:,3:7],d[:,7:10])
                sync={k:sync[k][:,c.PERM] for k in ('kin','allowance','gap')}
                for label,mask in [('force',active[valid]),('gap10',sync['gap']<.010),('proxyTransfer',support[valid])]:
                    friction.append(summaries(n,name+'_'+label,sync,mask,slip[valid],f[valid]))
                for t,h in zip(*np.where(high)):
                    events.append(dict(source=n,model=name,start_ns=z['start'][t],proxy_ns=z['proxy_ns'][t],
                        sim_ns=z['start'][t]+500000*z['step'][t],wheel=['FL','FR','RL','RR'][h],gap_m=g[t,h],
                        effort_proxy=a[t,h],mit_proxy=b[t,h],sim_N=f[t,h],sim20mean_N=getnormal(z,other,name,t,h),
                        sim_slip_m_s=norm[t,h]if active[t,h]else '',speed_error=sc[t,h]))
    for k,rows in [('同刻载荷',stats),('轮对滑移',friction),('配对区间',bands),('分向逐轮',axes),('近地逐项',events)]:
        c.csv_out(out/(k+'.csv'),rows)
        print(k,len(rows))

def getnormal(z,other,name,t,h):
    if name in c.NAMES:return z['normal'][t,c.NAMES.index(name),h]
    return other['normal'][t,list(GRID).index(name),h]

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
