"""Reconcile D's integrated errors, chronological interventions and truncated source tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

from s2r_jointpatrol import turn_score as prior
from s2r_jointpatrol.turn_clock import MS,STEP,restrict
from s2r_sweep.clock_review import table
from s2r_prefix import turns

from . import coast_run as runner, coast_measure as meas, coast_select as select
from .coast_run import require,sim,free,save


def contrast(a,b,mask):
    """MSE changes in a time window, normalized by the full sequence's sample count."""
    if (a.shape!=b.shape or mask.dtype.kind!='b' or mask.shape!=(len(a),)
        or not mask.any() or not np.isfinite([a[mask],b[mask]]).all()):
        raise ValueError('invalid support')
    x,y=a[mask],b[mask]
    delta=y-x
    cross=2*np.sum(x*delta)/a.size
    energy=np.sum(delta**2)/a.size
    change=np.sum(y*y-x*x)/a.size
    np.testing.assert_allclose(change,cross+energy,atol=1e-12,rtol=1e-10)
    return dict(before_rmse=prior.rms(x),after_rmse=prior.rms(y),
                cross=cross,energy=energy,delta_mse=change)


def phases(t,bounds,tags):
    if (len(bounds)!=len(tags)+1 or t[0]<bounds[0] or t[-1]!=bounds[-1]
        or min(np.diff(bounds))<=0 or min(np.diff(t))<=0):
        raise ValueError('clock coverage')
    masks=[]
    for i,(event,phase) in enumerate(tags):
        a,b=bounds[i:i+2]
        use=(t>=a)&((t<b) if i+1<len(tags) else (t<=b))
        if phase=='active':
            split=t<a+1000*MS
            masks.extend([(event,'restart',use&split),(event,'cruise',use&~split)])
        else:masks.append((event,phase,use))
    if any(not m.any() for _,_,m in masks) or not np.all(sum(m for _,_,m in masks)==1):
        raise ValueError('partition')
    return masks


def sequence(candidate):
    return ('base',*(candidate+'_first'+str(i) for i in (1,2,3)),candidate)


def comparisons(candidate):
    for chain in [('base','first1','first2','first3','online'),sequence(candidate)]:
        for i,(a,b) in enumerate(zip(chain,chain[1:])):
            yield a,b,i,'increment'
        yield chain[0],chain[-1],0,'net'
    for arm in ('xy_first','z_first','tape_first','delay5',candidate+'_delay5'):
        yield 'base',arm,0,'sensitivity'
    yield 'tape_first','first1',0,'feedback'


def first_change(a,b,start,i):
    """Separate instantaneous coupling, subsequent policy output and wheel-command changes."""
    injected=int(b['events'][i,3])
    point,rem=divmod(injected-int(start),STEP)
    require(not rem and point>0,'injection clock')
    h1,h2=a['history'],b['history']
    np.testing.assert_array_equal(h1[:point],h2[:point])
    np.testing.assert_array_equal(h1[point,:7],h2[point,:7])
    np.testing.assert_array_equal(h1[point,10:],h2[point,10:])
    np.testing.assert_array_equal(h1[point,7:10],b['readings'][i,:3])
    np.testing.assert_array_equal(h2[point,7:10],b['readings'][i,3:])
    changed=np.flatnonzero(np.abs(h1[:,41]-h2[:,41])>1e-10)
    require(len(changed) and changed[0]>point,'wheel response')
    first=changed[0]
    mit=None if np.array_equal(a['mit'],b['mit']) else prior.prefix(a,b,start,i)
    speed_diff=b['mit'][:,15,1]-a['mit'][:,15,1]
    altered=np.flatnonzero(speed_diff)
    rr=None if not len(altered) else (b['tick'][altered[0]]-injected)/MS
    if mit is not None:require(rr is None or rr>=mit,'right rear MIT')
    return dict(applied_ns=injected,first_mit_ms=mit,first_rr_target_ms=rr,
                first_rr_speed_ms=(first-point)*STEP/MS,
                first_rr_delta=h2[first,41]-h1[first,41],
                rr_target_count=len(altered),rr_target_delta_rms=prior.rms(speed_diff),
                rr_target_delta_max=np.max(np.abs(speed_diff)))


def inspect(path,candidate):
    _,raw,args,labels=sim.archive('D12')
    times=args['t'][1:]
    masks=phases(times,*turns.segments(raw,args))
    dt=times-args['t'][0]
    split=[]
    links=[]
    errors={}
    for arm in runner.arms(candidate):
        z=prior.records(path,'D12',arm)
        obs=meas.joined(raw,args,z)
        pose=(obs['sim']-obs['actual'])[1:]
        e=obs['gyro'][1:]
        errors[arm]=dict(rr=pose[:,15],gyro=e,gyro_x=e[:,0],gyro_y=e[:,1],gyro_z=e[:,2],
                         yaw=obs['yaw'][1:],wheel=pose[:,12:],leg=pose[:,:12],tilt=obs['tilt'][1:])
    all_samples=np.ones_like(times,dtype=bool)
    resolved={}
    for before,after,index,purpose in comparisons(candidate):
        key=dict(before=before,after=after,comparison=purpose)
        if purpose!='feedback':
            x,y=[prior.records(path,'D12',a) for a in (before,after)]
            step=first_change(x,y,args['t'][0],index)
            require((step['first_mit_ms'] is None)==(after=='tape_first'),'policy evidence')
            links.append(dict(sequence='D12',event=list(labels)[index],**key,**step))
            del x,y
        for signal,old in errors[before].items():
            new=errors[after][signal]
            total=0.
            for event,phase,m in masks+[('total','all',all_samples)]:
                row=contrast(old,new,m)
                if phase=='all':
                    np.testing.assert_allclose(total,row['delta_mse'],rtol=1e-10,atol=1e-12)
                else:total+=row['delta_mse']
                resolved[before,after,signal,event,phase]=row['delta_mse']
                split.append(dict(**key,signal=signal,event=event,phase=phase,frames=int(m.sum()),
                     from_ms=dt[m][0]/MS,through_ms=dt[m][-1]/MS,**row))
    for chain in [('base','first1','first2','first3','online'),sequence(candidate)]:
        for signal in errors['base']:
            for event,phase,_ in masks+[('total','all',all_samples)]:
                part=(signal,event,phase)
                net=resolved['base',chain[-1],*part]
                effects=sum(resolved[left,right,*part] for left,right in zip(chain,chain[1:]))
                np.testing.assert_allclose(net,effects,rtol=1e-10,atol=1e-12)
    for k in free.DEV:
        _,_,args,_=sim.archive(k)
        a,b=[prior.records(path,k,arm) for arm in ('base',candidate)]
        links.append(dict(sequence=k,event=k,before='base',after=candidate,comparison='net',
                          **first_change(a,b,args['t'][0],0)))
    return split,links


def prefix(job):
    path,key,candidate=job
    _,raw,args,labels=sim.archive(key)
    clock=args['t']
    start=runner.initial(key,raw,args)
    z=prior.records(path,key,candidate)
    rows=[]
    for i,event in enumerate(labels):
        due=z['events'][:i+1,2]
        stamps,gyro=restrict(raw['raw_imu_send_ns'],raw['raw_imu'][:,3:6],due)
        n=clock.searchsorted(due[-1]+20*MS,'right')
        count=raw['cmd_t'].searchsorted(z['tick'][2*n-1],'right')
        req=dict(cmd=raw['cmd'][:count],cmd_board_ns=raw['cmd_t'][:count])
        local=runner.integrate(dict(args,cmd=req,t=clock[:n]),start,candidate,stamps,gyro)
        for k in ('events','readings','shaped','tick','walk','mit','history','sensor'):
            np.testing.assert_array_equal(local[k],z[k][:len(local[k])])
        require(len(local['history'])==40*n and len(local['events'])==i+1 and
                np.isfinite(gyro).all(axis=1).sum()==i+1,'prefix')
        rows.append(dict(sequence=key,event=event,arm=candidate,finite_samples=i+1,
                         last_se2_ns=req['cmd_board_ns'][-1],last_gyro_ns=stamps[-1],due_ns=due[-1],
                         ticks=int(2*n),state_mit_sha=sim.fingerprint(local['history'],local['mit'])))
    return rows


def run(path,dest):
    candidate=select.validate(path,dest)
    totals,axes,windows,changes=meas.gather(path,['D12'],runner.arms(candidate))
    split,links=inspect(path,candidate)
    jobs=[(path,k,candidate) for k in sim.KEYS]
    with ProcessPoolExecutor(4) as pool:
        checks=[row for rows in pool.map(prefix,jobs) for row in rows]
    require(len(checks)==8,'truncated runs')
    summary=[]
    for row in totals:
        arm=row['arm']
        subset=[z['abs_deg'] for z in windows if z['arm']==arm]
        require(len(subset)==4,'brakes')
        summary.append(dict(arm=arm,brake_mae=np.mean(subset),max_brake_error=max(subset),
                             **{k:row[k] for k in (*select.GUARDS,'right_rear_rmse','yaw_end_deg',
                                 'worst_leg_axis','worst_wheel_axis','worst_gyro_axis')}))
    sizes={}
    for name,values in [('D汇总',summary),('D全程',totals),('D逐轴',axes),('D制动',windows),
                        ('D时钟',changes),('D分解',split),('首响应',links),('截断',checks)]:
        table(dest,name,values)
        sizes[name]=len(values)
    for p in dest.glob('C*.csv'):sizes[p.stem]=len(meas.read(p))
    from . import coast_speeds
    sizes['D轮速拆分']=coast_speeds.run(path,dest,phases)
    _,_,args,_=sim.archive('D12')
    save(dest/'摘要.json',dict(offline=True,hardware=False,fresh_sessions=0,selection_group='C',
         prior_manifest=runner.PIN,urdf_sha256=prior.URDF_DIGEST,source=free.REF,
         preset='SR9 full',params=args['params'].tolist(),lag_us=sim.base.old.LAG,step_ns=STEP,
         selection_sha256=free.sha(dest/'选择.json'),candidate=candidate,regression_group='D12',
         new_weights=False,clock_ms=20,rollouts=38,truncated_rollouts=len(checks),
         previous_arm_matches=14,csv_rows=dict(sorted(sizes.items())),D12=summary))
    print('MATCH',candidate,'D12',sizes,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
