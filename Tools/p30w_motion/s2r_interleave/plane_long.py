"""Additional full D12 continuous policy-only evaluation. No calibration from D."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_crossdepth.phase_run import split
from s2r_support.plant import base,sample,pose,angles,require,real,AXES,STEP,MS
from s2r_rate.load import better

def run(job):
    from .plane_run import drive
    mode,par=job
    require(par['train']=='C' and par['side']==1.,'C only')
    key,r,a,parts=split(None)
    p=base.order(r['joint_names'],AXES)
    z,state,seed,marks=drive(key,mode,False,par,r,a)
    history=z['history']
    start=a['t'][0]
    grid=start+np.arange(len(history))*STEP
    end=grid[-1]+STEP
    command=real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd'])
    saved=real.ROOT/'unit_tests/task_p30w_s2r_support/main/迁移/试验.csv'
    ref=real.load_rows(saved)[0]
    fingerprint=real.fingerprint(history)
    mit=real.fingerprint(z['mit'])
    require(len(marks)==1 and seed<start and seed==int(ref['cutoff_ns']) and
        int(ref['steps'])==len(history) and command==ref['command'],'seed or clock')
    if mode=='base':require(ref['history']==fingerprint and ref['control']==mit,'D12 regression')
    joint,it=r['send_ns'],r['raw_imu_send_ns']
    stats=[]
    axes=[]
    for label,l,h in [('D12',start,end),*parts]:
        j=slice(*joint.searchsorted([l,h]))
        i=slice(*it.searchsorted([l,h]))
        require(np.max(np.diff(joint[j]))<=4*MS and np.max(np.diff(it[i]))<=10*MS,'feedback gap')
        x=sample(grid,history,joint[j],STEP)
        error=np.c_[x[:,10:22]-r['q'][j][:,p[:12]],x[:,38:42]-r['dq'][j][:,p[12:]]]
        imu=r['raw_imu'][i]
        _,_,tilt=pose(it[i],imu,sample(grid,history,it[i],STEP))
        info=dict(clip=label,change=mode,t0=l,t1=h)
        row=angles(info,r,z,grid,l,h)
        row.update(joint_count=len(error),leg=real.rms(error[:,:12]),wheel=real.rms(error[:,12:]),
            rear=real.rms(error[:,14:]),peak=max(tilt),state_sha=fingerprint,command=command,mit_sha=mit)
        if mode=='base' and label=='D12':
            for k in ('leg','wheel','gyro','yaw_deg','tilt_deg','end_deg'):
                require(abs(row[k]-float(ref[k]))<1e-9,k)
        stats.append(row)
        axes.extend(dict(**info,axis=axis,unit='rad' if n<12 else 'rad/s',rmse=real.rms(error[:,n]))
                    for n,axis in enumerate(AXES))
    print(mode,'full D',stats[0]['yaw_deg'],stats[0]['wheel'],flush=True)
    return stats,axes

def panel(locks):
    par,=[r for r in locks if r['side']==1 and r['train']=='C']
    with ProcessPoolExecutor(3) as pool:
        result=list(pool.map(run,[(k,par) for k in ('base','radius','calf')]))
    stats=[r for v,_ in result for r in v]
    axes=[r for _,v in result for r in v]
    old={(r['clip'],r['axis']):r['rmse'] for r in axes if r['change']=='base'}
    for v in axes:v.update(difference=v['rmse']-old[v['clip'],v['axis']])
    for r in stats:
        orig=next(v for v in stats if v['change']=='base' and v['clip']==r['clip'])
        group=[v for v in axes if (r['clip'],r['change'])==(v['clip'],v['change'])]
        require(len(group)==16,'axes')
        r.update(improve=better(orig,r),axes_worse=sum(v['difference']>0 for v in group))
    return stats,axes
