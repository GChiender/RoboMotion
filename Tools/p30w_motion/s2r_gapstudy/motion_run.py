"""Offline-only MuJoCo paired replays. Never publish a target."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_driveclock.plant import sim

import mujoco
import numpy as np

from s2r_crossdepth.phase_run import split, base, roll, real, require, output, sha, sample
from s2r_driveclock.plant import predict, replay, held, STEP
from s2r_impulse.hold_run import LAG
from s2r_unified import periodic_input as raw
from s2r_frameguard.motion_score import angles
from .motion import projection, relative, MS

PARENT=real.ROOT/'unit_tests/task_p30w_s2r_unified'
PINS=dict(periodic='277a7792a354154cd4080cb94a35fa6e3bf84f8353ae4e63366a63c0c85f97de',
          motion='9b5f6dd69753c2ad39fed4374217dd74e1c178967e68ee9f04077349f585f9cd')
SHARDS={'min':'04033670cb769f38c49024a0f749bda42fcdee95232b6894f1ad1873e9525183',
        'median':'3ef6038ed2683a4c129e4e36f2c06189d31ebae249e62c9d4f42fd3db3166b3b',
        'max':'e7aaa3616089cab5d5969f18fae9e41a43cafb83d39d054f7ebe620531238a7a'}

def evidence():
    require(sha(raw.URDF)==raw.SHA,'urdf')
    for group,h in PINS.items():
        manifest=PARENT/group/'SHA256SUMS'
        require(sha(manifest)==h,group)
        for row in manifest.read_text().splitlines():
            digest,path=row.split('  ',1)
            require(sha(real.ROOT/path)==digest,path)
    events=real.load_rows(PARENT/'periodic/正式/事件.csv')
    targets=sorted((r for r in events if r['channel']=='target'),key=lambda r:int(r['board_gap']))
    require(len(targets)==137,'event count')
    blocks={}
    clocks=[]
    for name,event in zip(SHARDS,(targets[0],targets[68],targets[-1]),strict=True):
        label=event['span'][0]
        jobs,spans,_=raw.source(label)
        digest,data=raw.read(jobs[int(event['before_shard'])-1])
        require(digest==SHARDS[name],'raw clock')
        z=data['target']
        i=z[:,0].searchsorted(int(event['previous_board']))
        t,host,_,lines,heart=z[i:i+251].T
        left,right=spans[int(event['span'][1:])-1]
        require(left<=host[0]<=host[-1]<=right and len(t)==251 and lines[0]==int(event['before_line'])
            and t[1]==int(event['board']) and t[2]-t[1]==int(event['next_board'])
            and (heart>=0).all() and (np.diff(heart)%200==1).all() and (np.diff(t)>0).all()
            and np.max(np.diff(t[1:]))<=4*MS,'sequence')
        blocks[name]=t-t[0]
        clocks.extend(dict(profile=name,span=event['span'],event=event['order'],shard=event['before_shard'],
                           line=lines[j],seq=j,board_ns=t[j],elapsed_ns=t[j]-t[0],heart=heart[j])
                      for j in range(len(t)))
    return blocks,clocks,events

def actual(r,grid,events):
    rows=[]
    t=r['raw_target_send_ns']
    for e in events:
        if e['span']!='D1':continue
        require(int(e['board'])<grid[0] or int(e['previous_board'])>grid[-1],'real overlap')
        if e['channel']!='target':continue
        before,end=int(e['previous_board']),int(e['board'])
        i=t.searchsorted(before)
        require(t[i]==before and t[i+1]==end,'D event')
        ix=(r['send_ns']>before)&(r['send_ns']<end)
        ii=(r['raw_imu_send_ns']>before)&(r['raw_imu_send_ns']<end)
        ci=slice(r['cmd_t'].searchsorted(before,'right')-1,r['cmd_t'].searchsorted(end,'right'))
        u=r['raw_target'][i:i+2,3::4]
        require(np.all(u[:,:,4]==5) and not r['cmd'][ci].any() and ix.any() and ii.any(),'state')
        rows.append(dict(order=e['order'],previous_ns=before,end_ns=end,gap_ms=(end-before)/MS,
             next_ms=(t[i+2]-end)/MS,excess_500_ms=(t[i+500]-before)/MS-1000,
             to_start_s=(grid[0]-end)/1e9,se2_abs_max=np.abs(r['cmd'][ci]).max(),kd=u[0,0,4],
             state=int(ix.sum()),imu=int(ii.sum()),wheel_abs=np.abs(r['dq'][ix][:,3::4]).max(),
             wz_abs=np.abs(r['raw_imu'][ii,5]).max()))
    require(len(rows)==4,'D count')
    return rows

def phases(t,u,parts):
    kd=u[:,12:,4]
    require((kd==kd[:,0,None]).all(),'mode')
    changes=np.flatnonzero(np.diff(kd[:,0]))+1
    speeds=np.flatnonzero(np.any(np.diff(u[:,12:,1],axis=0)!=0,axis=1))+1
    for name,on,off in parts:
        start,stop=changes[(t[changes]>=on)&(t[changes]<off+400*MS)]
        require(kd[start,0]==3 and kd[stop,0]==5 and t[start]<off<t[stop],'turn events')
        candidates=speeds[(speeds>start)&(speeds<stop)]
        mid=candidates[np.argmin(abs(t[candidates]-(on+off)//2))]
        for phase,k in [('engage',start),('drive',mid),('brake',stop)]:
            yield name,phase,k

def isolate(r,z,state,t,u,grid,old):
    ticks=np.r_[z['tick'][0]-10*MS,z['tick']]
    source=np.concatenate([old[None],z['mit']])
    tape=held(ticks,source,grid,LAG)
    y,_=replay(state['world'],state[0],tape)
    np.testing.assert_array_equal(y,z['history'])
    grid=grid[:4_000_000_000//STEP]
    recorded=held(t,u,grid,LAG)
    primary=tape[:len(grid)]
    rows=[]
    jt=r['send_ns']
    it=r['raw_imu_send_ns']
    i=slice(*it.searchsorted([grid[0],grid[-1]]))
    for name in ('native','legs','wheels','both'):
        v=primary.copy()
        if name in ('legs','both'):v[:,:12]=recorded[:,:12]
        if name in ('wheels','both'):v[:,12:]=recorded[:,12:]
        x,_=replay(state['world'],state[0],v)
        if name=='native':np.testing.assert_array_equal(x,y[:len(grid)])
        tilt=roll.score.old.inclination(r['raw_imu'][i,6:10],sample(grid,x,it[i],STEP)[:,[4,5,6,3]])
        row=dict(replace=name,steps=len(grid),peak_tilt_deg=np.max(tilt),min_z_m=x[:,2].min(),
                 state_sha=real.fingerprint(x),control_sha=real.fingerprint(v))
        for th in (15,30,60):
            hit=np.flatnonzero(tilt>th)
            row['first%d_s'%th]=(it[i][hit[0]]-grid[0])/1e9 if len(hit) else None
        rows.append(row)
    return rows

def full(r,a,z,state,t,u,grid):
    y,_=replay(state['world'],state[0],held(t,u,grid,LAG))
    np.testing.assert_array_equal(y[0],z['history'][0])
    it=r['raw_imu_send_ns']
    filt=(it>=grid[0])&(it<grid[-1])
    vals=it[filt]
    metrics=[]
    for policy,x in [('SR9',z['history']),('raw_open',y)]:
        tilt=roll.score.old.inclination(r['raw_imu'][filt,6:10],sample(grid,x,vals,STEP)[:,[4,5,6,3]])
        row=dict(policy=policy,samples=len(tilt),peak_tilt_deg=np.max(tilt),min_z_m=x[:,2].min(),
                 state_sha=real.fingerprint(x))
        for th in (15,30,60):
            hit=np.flatnonzero(tilt>th)
            row['first%d_s'%th]=(vals[hit[0]]-grid[0])/1e9 if len(hit) else None
        limit=vals[np.flatnonzero(tilt>15)[0]] if np.any(tilt>15) else grid[-1]
        row.update(angles({},r,dict(history=x),grid,grid[0],limit))
        metrics.append(row)
    return metrics

def score(tag,a,r,p,clock,x,ref,on):
    def select(t,maxgap):
        i=slice(*t.searchsorted([on,on+400*MS]))
        require(t[i][0]-on<maxgap and on+400*MS-t[i][-1]<maxgap and np.max(np.diff(t[i]))<=maxgap,'coverage')
        return i
    st,it=r['send_ns'],r['raw_imu_send_ns']
    j,i=select(st,4*MS),select(it,10*MS)
    obs=np.c_[r['q'][j][:,p[:12]],r['dq'][j][:,p[12:]]]
    def model(y):
        v=sample(clock,y,st[j],STEP)
        return np.c_[v[:,10:22],v[:,38:]]
    q,b=model(x),model(ref)
    delta,shift=q-obs,q-b
    m=sample(clock,x,it[i],STEP)
    orig=sample(clock,ref,it[i],STEP)
    imu=r['raw_imu'][i]
    pred,truth=relative(m[:,[4,5,6,3]],imu[:,6:10])
    _,ctrl=relative(m[:,[4,5,6,3]],orig[:,[4,5,6,3]])
    tilt=roll.score.old.inclination(imu[:,6:10],m[:,[4,5,6,3]])
    axes=[dict(**tag,axis=k,unit='rad' if j<12 else 'rad/s',rmse=real.rms(delta[:,j]),
               baseline=real.rms((b-obs)[:,j]),shift_rms=real.rms(shift[:,j]),peak_shift=np.abs(shift[:,j]).max())
          for j,k in enumerate(a['names'])]
    stats=dict(**tag,joint=len(obs),imu=len(truth),leg=real.rms(delta[:,:12]),wheel=real.rms(delta[:,12:]),
               yaw=real.rms(pred-truth),yaw_end=pred[-1]-truth[-1],gyro_z=real.rms(m[:,9]-imu[:,5]),
               peak_tilt_deg=max(tilt),leg_shift=real.rms(shift[:,:12]),wheel_shift=real.rms(shift[:,12:]),
               yaw_shift=real.rms(pred-ctrl),end_shift=pred[-1]-ctrl[-1],yaw_peak_shift=max(abs(pred-ctrl)),
               truth_deg=truth[-1],baseline_deg=ctrl[-1],sim_deg=pred[-1],minimum_z=x[:,2].min())
    return stats,axes

def launch(dest):
    blocks,clocks,events=evidence()
    key,r,a,parts=split(None)
    grid=a['t'][0]+np.arange(len(a['t'])*40)*STEP
    gaps=actual(r,grid,events)
    p=base.order(r['joint_names'],a['names'])
    mt=r['raw_target_send_ns']
    sl=slice(*mt.searchsorted([grid[0]-50*MS,grid[-1]+50*MS]))
    t=mt[sl]
    tape=r['raw_target'][sl][:,p]
    require((np.diff(t)>0).all() and np.diff(t).max()<=4*MS and (np.diff(tape[:,:,6],axis=0)%200==1).all(),'MIT')
    u=tape[:,:,:6]
    jobs=list(phases(t,u,parts))
    picks={k:grid.searchsorted(t[k]-20*MS) for name,phase,k in jobs}
    install=sim.prior.install
    initials=[]
    def capture(runner,*args):
        result=install(runner,*args)
        initials.append(runner.world.previous.copy())
        return result
    with patch.object(sim.prior,'install',capture):
        z,state,seed=predict(key,r,a,{0,*picks.values()})
    old,=initials
    arms=isolate(r,z,state,t,u,grid,old)
    print('arms',arms,flush=True)
    baseline,=[row for row in real.load_rows(PARENT/'motion/正式/运行.csv') if row['key']==key and row['mm']=='0']
    require(real.fingerprint(z['history'])==baseline['state'] and real.fingerprint(z['mit'])==baseline['mit']
             and seed==int(baseline['seed']) and seed<grid[0],'same SR9')
    history=full(r,a,z,state,t,u,grid)
    print('full',history,flush=True)
    runs,windows,axes=[],[],[]
    for clip,phase,k in jobs:
        idx=picks[k]
        snap=state[idx]
        on=t[k]
        clock=grid[idx:grid.searchsorted(on+400*MS)]
        original=held(t,u,clock,LAG)
        ref=None
        for label,policy in [('none','original')]+[(label,policy) for label in blocks for policy in ('latest','queue')]:
            tag=dict(clip=clip,phase=phase,profile=label,policy=policy)
            if label=='none':
                controls=original
                updated=on
                delay=0
                gap=on-t[k-1]
            else:
                arrivals=t[k-1]+blocks[label]
                mapping=projection(t[k-1:k+320],arrivals,policy)
                new_t=np.r_[t[k-30:k-1],arrivals]
                new_u=np.concatenate([u[k-30:k-1],u[k-1+mapping]])
                require(new_t[0]<clock[0]-4*MS and clock[-1]<new_t[-1],'command support')
                controls=held(new_t,new_u,clock,LAG)
                updated=arrivals[1]
                gap=updated-t[k-1]
                delay=updated-on
            x,tau=replay(state['world'],snap,controls)
            if ref is None:ref=x
            np.testing.assert_array_equal(x[0],z['history'][idx])
            diff=np.flatnonzero(np.any(controls!=original,axis=(1,2)))
            same=diff[0]+1 if len(diff) else len(x)
            require(not len(diff) or clock[same-1]>=on,'no pre-event perturbation')
            np.testing.assert_array_equal(x[:same],ref[:same])
            stats,rows=score(tag,a,r,p,clock,x,ref,on)
            axes.extend(rows)
            windows.append(stats)
            runs.append(dict(**tag,nominal_ns=on,previous_ns=t[k-1],published_ns=updated,
                 extra_ms=delay/MS,gap_ms=gap/MS,start_ns=clock[0],steps=len(clock),changed_steps=len(diff),
                 common_samples=same,state_sha=real.fingerprint(x),control_sha=real.fingerprint(controls),
                 torque_sha=real.fingerprint(tau)))
        print(clip,phase,flush=True)
    require(len(windows)==84 and len(axes)==84*16,'jobs')
    receipt=dict(device=raw.DEVICE,urdf=raw.SHA,parent=PINS,shards=SHARDS,online=False,independent=False,
                 nominal_sha=real.fingerprint(t,tape),seed_ns=seed,step_ns=int(STEP),lag_ns=LAG.tolist(),
                 start_ns=int(grid[0]),steps=int(len(grid)*3+4*(4_000_000_000//STEP)+sum(r['steps'] for r in runs)),
                 numpy=np.__version__,mujoco=mujoco.__version__,states=baseline['state'],policy=baseline['mit'])
    dest.mkdir(exist_ok=False,parents=True)
    for name,rows in [('拆分',arms),('注入时钟',clocks),('实测间隔',gaps),('长段',history),('运行',runs),('分窗',windows),('逐轴',axes)]:
        output(dest,name,rows)
    (dest/'来源.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    from .motion_report import report
    report(dest,runs,windows,axes,gaps,history,receipt,arms)

if __name__=='__main__':
    launch(Path(sys.argv[1]))
