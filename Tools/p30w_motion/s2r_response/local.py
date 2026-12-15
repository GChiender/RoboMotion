"""Conditional short rollouts with board-published MIT only. No observed state after each start."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from s2r_pivot import free
from s2r_pivot.free import MS,STEP,phase,base,sha,require,mj,DEV,CHECK
from s2r_sweep import seeded
from s2r_sweep.clock_math import jumps
from s2r_sweep.clock_review import table
from s2r_coast import load_contact as geom
from .context import HERE,write,load
from . import params,sampling,roll
from .params import GRID,local_times
H=np.array([20,50,100,200])
METRICS=('leg','wheel','gyro','tilt')

def inputs(raw,args):
    names=args['names']
    order=[list(raw['joint_names']).index(n) for n in names]
    require(sorted(order)==list(range(16)),'joint names')
    t=sampling.slices(args['t'])
    jt,it,mt=(raw[k] for k in ('send_ns','raw_imu_send_ns','raw_target_send_ns'))
    for clock,limit in ((jt,4),(it,10),(mt,4)):
        left=clock.searchsorted(t[0]-5*MS)-1
        right=clock.searchsorted(t[-1]+200*MS)+1
        require(0<=left<right<=len(clock) and max(np.diff(clock[left:right]))<=limit*MS,'timing gap')
    require(jumps(raw['raw_target'][left:right])==0,'sequence gap')
    j=local_times(jt,t,4*MS);a=local_times(it,t,10*MS)
    physics=t[0]+np.arange(400*len(t))*STEP
    delay=np.r_[[4*MS]*4,[0]*12].astype(np.int64)
    idx=sampling.schedule(mt,4*MS,physics,delay)
    u=raw['raw_target'][idx,order,:6]
    require(np.isfinite(u).all() and (u[:,:,3:5]>=0).all() and (u[:,:,5]>0).all()
        and (u[:,12:,4]==u[:,12:13,4]).all() and np.isin(u[:,12:,4],[3.,5.]).all(),'invalid MIT')
    u=u.reshape(len(t),400,16,6)
    kd=u[:,:,12,4]
    tag=np.select([(kd==5).all(1),(kd==3).all(1)],['stand','walk'],'switch')
    return dict(t=t,jt=jt[j],it=it[a],q=raw['q'][j][:,order],v=raw['dq'][j][:,order],
                imu=raw['raw_imu'][a],mit=u,mode=tag,names=names)

def start(r,p,k,ids):
    w=r.world
    m,d=w.model,w.data
    mj.mj_resetData(m,d)
    d.qpos[w.qi[:12]]=p['q'][k,:12]
    d.qvel[w.vi]=p['v'][k]
    d.qpos[3:7]=seeded.tilt(p['imu'][k,6:10],0.)
    d.qvel[3:6]=p['imu'][k,3:6]
    d.qpos[2]-=seeded.clearance(m,d,p['names']).min()
    mj.mj_forward(m,d)
    _,edge=geom.points(m,d,ids)
    require(abs(min(edge[:,2]))<1.e-7,'height')
    d.qvel[:3]=-(geom.jac(m,d,ids,edge)@d.qvel).mean(0)
    d.qacc_warmstart[:]=0.
    return np.r_[d.qpos[2],edge[:,2],d.qvel[:3]]

def rollout(job):
    out,key,args,i=job
    p=DATA[key]
    phase.WORK=base.policy_clock.WORK=HERE
    r=phase.independent(args['cmd'],args['t'],base.old.LAG,args['params'])
    w=r.world
    require(w.model.opt.timestep==.0005 and r.data is w.data and
            list(r.actor.driver.walk.names)==p['names'],'robot')
    roll.attach(w.model,w.vi,GRID[i])
    ids=geom.wheel_ids(w.model,p['names'])
    x=np.empty((len(p['t']),4,42))
    init=[]
    for k,control in enumerate(p['mit']):
        init.append(start(r,p,k,ids))
        changes=np.flatnonzero((control[1:]!=control[:-1]).any(axis=(1,2)))+1
        cuts=np.unique(np.r_[0,changes,H*2])
        n=0
        for a,b in zip(cuts,cuts[1:]):
            r._advance(control[a],int(b-a))
            if b==2*H[n]:
                x[k,n]=base.record(r)
                n+=1
        require(n==len(H) and not any(y.number for y in w.data.warning),'physics')
    require(np.isfinite(x).all(),'states')
    f=out/f'{key}_{i:02d}.npz'
    with f.open('xb') as io:np.savez_compressed(io,t=p['t'],jt=p['jt'],it=p['it'],axes=p['names'],mode=p['mode'],x=x,init=init)
    print(key,i,len(x),sha(f)[:9],flush=True)
    return f.name,sha(f)

DATA={}
def group(out,keys,n):
    import multiprocessing as mp
    DATA.clear()
    jobs=[]
    for key,raw,args,_ in free.source(keys):
        DATA[key]=inputs(raw,args)
        jobs.extend((out,key,dict(args,cmd=dict(cmd=np.zeros_like(args['cmd']['cmd']),cmd_board_ns=args['cmd']['cmd_board_ns'])),i)
                    for i in range(len(GRID)))
    with ProcessPoolExecutor(n,mp_context=mp.get_context('fork')) as pool:
        result=dict(pool.map(rollout,jobs))
    DATA.clear()
    return result

def evaluate(out,keys,hashes):
    for key,raw,args,_ in free.source(keys):
        p=inputs(raw,args)
        t=p['t'][:,None]+MS*H
        j=local_times(raw['send_ns'],t,4*MS)
        a=local_times(raw['raw_imu_send_ns'],t,10*MS)
        order=[list(raw['joint_names']).index(n) for n in args['names']]
        q=raw['pose'][j][:,:,order]
        imu=raw['raw_imu'][a]
        for i,cfg in enumerate(GRID):
            f=out/f'{key}_{i:02d}.npz'
            h=sha(f)
            require(hashes[f.name]==h,'changed')
            with np.load(f) as fp:z=dict(fp)
            for field in ['t','jt','it','mode']:np.testing.assert_array_equal(z[field],p[field])
            np.testing.assert_array_equal(z['axes'],p['names'])
            if not i:init=z['init']
            np.testing.assert_array_equal(init,z['init'])
            x=z['x']
            error=np.concatenate((x[:,:,10:22]-q[:,:,:12],x[:,:,38:42]-q[:,:,12:],x[:,:,7:10]-imu[:,:,3:6]),axis=2)
            tilt=seeded.inclination(imu[:,:,6:10].reshape(-1,4),x[:,:,[4,5,6,3]].reshape(-1,4)).reshape(t.shape)
            yield dict(series=key,trial=i,leg_rotor=cfg[0],wheel_rotor=cfg[1],friction=cfg[2],
                       source='短窗/'+f.name,digest=h),z,error,tilt

def metrics(y,g):
    m=np.sqrt((y*y).mean(0))
    rms=lambda x:np.sqrt((x*x).mean())
    return dict(leg=rms(m[:12]),wheel=rms(m[12:16]),gyro=rms(m[16:]),tilt=rms(g),
             leg_max=max(m[:12]),wheel_max=max(m[12:16]),gyro_max=max(m[16:]),peak=max(g),
             leg_axes=int(sum(m[:12]<=.02)),wheel_axes=int(sum(m[12:16]<=.15)),gyro_axes=int(sum(m[16:]<=.05)))

def select(rows):
    values=np.empty((len(GRID),len(DEV),len(H)*len(METRICS)))
    seen=set()
    for tag,z,e,g in rows:
        key=tag['series']
        i=tag['trial']
        require(key in DEV and (key,i) not in seen,'development')
        seen.add((key,i))
        values[i,DEV.index(key)]=[metrics(e[:,k],g[:,k])[m] for k in range(4) for m in METRICS]
    require(len(seen)==len(DEV)*len(GRID),'missing development')
    return params.rank(values),[dict(trial=i,loss=loss) for i,loss in enumerate(params.normalized(values))]

def pins():
    return {p.name:sha(p) for p in (HERE/'plan.md',Path(__file__),*[Path(m.__file__) for m in
      [params,sampling,free,phase,base,seeded,geom,roll]])}

def execute(out,n):
    out.mkdir()
    write(out/'设计.json',dict(pins=pins(),grid=GRID,horizons=H.tolist(),real_mit=True,device=False))
    c=group(out,DEV,n)
    choice,rank=select(evaluate(out,DEV,c))
    table(out,'选择',rank)
    write(out/'冻结.json',dict(c=c,choice=choice,plan=sha(out/'设计.json'),score=sha(out/'选择.csv')))
    pin=sha(out/'冻结.json')
    print('C locked',choice,GRID[choice],pin,flush=True)
    d=group(out,CHECK,n)
    require(sha(out/'冻结.json')==pin and load(out/'设计.json')['pins']==pins(),'source changed')
    write(out/'已复核.json',dict(d=d,frozen=pin))

if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]))
