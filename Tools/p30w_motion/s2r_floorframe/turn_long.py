"""Post-hoc localization of prolonged drift. Verify against the frozen unbroken trace."""
import numpy as np

def first(t,v,h,g):
    if (t.shape!=v.shape or not len(t) or not np.isfinite(v).all() or
            not (0<np.diff(t).min()<=np.diff(t).max()<=g*1_000_000)):raise ValueError('invalid samples')
    e=np.flatnonzero(np.diff(np.r_[False,v>h,False])).reshape(-1,2)
    for i,k in e:
        if t[k-1]-t[i]>=40_000_000:return int(t[i])
    return None

def trajectory(key):
    from .turn_run import MS,STEP,seed,replay,ref,sample,angle,yaw,digest,arm_tape,need
    stream,info,*_=all_data[key]
    jt,j,it,imu,tx,u=stream
    on=info['start_ns'];i=int(it.searchsorted(on));b=int(it[i])
    p=jt.searchsorted(b,'right')-1
    hist=slice(i-24,i+1)
    use=slice(jt.searchsorted(it[i-24],'right')-1,p+1)
    world,ids=robot
    wheels=set(ids)
    summary=[];timeline=[]
    for record in fixed[key]:
        arm=record['arm']
        config=transforms[arm.removesuffix('55')]
        f=config[2]
        d,h,_=seed(world,ids,config,it[hist],imu[hist],jt[use],j[use])
        ms=int(record['span_ms'])
        grid=b+np.arange(2*ms)*STEP
        command=arm_tape('wheel55' if arm.endswith('55') else 'record',b,grid,tx,u,None,None)
        need(h==record['history'] and digest(grid,command)==record['tape'],'history or command')
        contact=np.zeros(len(grid),dtype=bool)
        parts={}
        def tap(k,data):
            for c in data.contact:
                if c.efc_address<0 or c.dist>=0 or 0 not in c.geom:continue
                ident=max(c.geom)
                if ident not in wheels:
                    contact[k]=True
                    if ident not in parts:parts[ident]=k
        x,tau=replay(world,d,command,tap)
        need(digest(x,tau)==record['trace'],'changed full trace')
        y=f.restore(x)
        need(digest(y)==record['observed'],'changed sensor trace')
        ii,ik=sample(it,b,b+ms*MS,grid)
        ji,jk=sample(jt,b,b+ms*MS,grid)
        actual=ref.vertical(imu[ii,6:])
        pred=ref.vertical(y[ik][:,[4,5,6,3]])
        err=np.degrees(np.arccos(np.clip(np.sum(pred*actual,1),-1,1)))
        ey=angle(yaw(y[ik][:,[4,5,6,3]]),yaw(imu[ii,6:]))
        hip=np.max(abs(y[jk,10:14]-j[ji,:4,0]),axis=1)
        def rel(t):return None if t is None else (t-b)/MS
        def tilt(z):return np.degrees(np.arccos(np.clip(z[:,2],-1,1)))
        label=dict(clip=key,arm=arm,seed_ns=b)
        expected=next(r for r in scores if r['clip']==key and r['arm']==arm)
        need(abs(ref.rms(err)-float(expected['tilt']))<1.e-11,'aggregate')
        summary.append(dict(**label,hip20_ms=rel(first(jt[ji],hip,.02,4)),
              **{f'tilt{a}_ms':rel(first(it[ii],err,a,10)) for a in (3,10,30)},
              contact_ms=min(parts.values())*.5 if parts else None,
              first_geom=world.model.geom(min(parts,key=parts.get)).name if parts else '',
              geom_list='|'.join(sorted(world.model.geom(z).name for z in parts)),
              contact_samples=int(contact.sum()),min_height=x[:,2].min(),max_real_deg=tilt(actual).max(),
              max_model_deg=tilt(pred).max(),max_tilt_error=err.max(),yaw_error_end=ey[-1]))
        for n in range(0,ms,100):
            lo,hi=b+n*MS,b+min(ms,n+100)*MS
            a=(it[ii]>=lo)&(it[ii]<hi)
            z=(jt[ji]>=lo)&(jt[ji]<hi)
            sl=slice(n*2,(n+100)*2)
            timeline.append(dict(**label,t_ms=n,span_ms=min(ms-n,100),n_i=int(a.sum()),n_j=int(z.sum()),
                   tilt=ref.rms(err[a]) if a.any() else None,yaw=ref.rms(ey[a]) if a.any() else None,
                   hip_max=hip[z].max() if z.any() else None,contact_n=int(contact[sl].sum()),min_z=x[sl,2].min()))
    print(key,len(summary),len(timeline),flush=True)
    return summary,timeline

def main(p):
    global robot,transforms,all_data,fixed,scores
    from .turn_run import (HERE,world,prior,frozen,capture,FILES,ref,read,need,
                           ProcessPoolExecutor,multiprocessing)
    need(p.parent==HERE,'output')
    frozen()
    robot=world()
    transforms,pars=prior()
    latest=max(pars['cuts'].values())
    all_data={k:capture(k,latest) for k in FILES}
    frozen_rows=read(p/'轨迹.csv')
    scores=read(p/'整段.csv')
    fixed={k:[r for r in frozen_rows if r['clip']==k and r['shift']=='-2'] for k in FILES}
    need(all(len(v)==12 for v in fixed.values()),'arms')
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork')) as pool:
        out=list(pool.map(trajectory,FILES))
    for j,title in enumerate(['失配','整段分时']):
        ref.dump(p/(title+'.csv'),[r for group in out for r in group[j]])
if __name__=='__main__':
    from pathlib import Path
    import sys
    main(Path(sys.argv[1]))
