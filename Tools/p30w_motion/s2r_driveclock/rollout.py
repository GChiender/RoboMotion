"""Challenge the local fit in the closed loop. No measured state is supplied after opening."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import json,sys
import numpy as np
from .plant import predict,STEP,sim,sample
from .recording import records,extract,lat,real,MS,require,order,sha
from .metrics import score,output
from .calibrate import ref

def forecast(k,r,a,lag):
    timed=sim.phase.transfer.timed
    install=sim.prior.install
    orig=timed.r.held
    steps=int(lag*2)
    changes=[]
    def prepare(r,p,b):
        result=install(r,p,b)
        require(r.events==timed.sequence(4,10,[0,8]),'baseline')
        r.events=timed.sequence(4,10,[0,8,steps])
        return result
    def hold(delay,new,old,age):
        frozen=orig(delay,new,old,age)
        if age<steps:
            changes.append(int(np.any(frozen[-4:]!=old[-4:])))
            frozen[-4:]=old[-4:]
        return frozen
    with patch.object(sim.prior,'install',prepare),patch.object(timed.r,'held',hold):
        z,_,previous=predict(k,r,a,set())
    require(bool(sum(changes))==bool(lag),'intervention')
    return z,previous,sum(changes)

def evaluate(name,lag,r,a,z,previous,count,on,off):
    perm=order(r['joint_names'],a['names'])
    grid=a['t'][0]+np.arange(len(z['history']))*STEP
    jt,it=r['send_ns'],r['raw_imu_send_ns']
    sel=(jt>=on)&(jt<off+200*MS)
    isel=(it>=on)&(it<off+200*MS)
    y=r['raw_imu'][isel]
    truth=r['pose'][sel][:,perm]
    states=sample(grid,z['history'],jt[sel],STEP)
    delta=np.c_[states[:,10:22],states[:,38:]]-truth
    obs=sample(grid,z['history'],it[isel],STEP)
    quat=obs[:,[4,5,6,3]]
    gyro=obs[:,7:10]-y[:,3:6]
    tilt=score.old.inclination(y[:,6:10],quat)
    yaw=score.yaw(quat)-score.yaw(y[:,6:10])
    yaw=np.degrees(yaw-yaw[0])
    return dict(clip=name,lag=lag,seed_ns=previous,changed_intervals=count,on_ns=on,off_ns=off,rows=len(delta),samples=len(y),
       leg_rmse=real.rms(delta[:,:12]),wheel_rmse=real.rms(delta[:,12:]),gyro_rmse=real.rms(gyro),
       tilt_rmse_deg=real.rms(tilt),tilt_peak_deg=max(abs(tilt)),yaw_rmse_deg=real.rms(yaw),yaw_end_deg=yaw[-1],
       min_z=float(states[:,2].min()),max_z=float(states[:,2].max()),
       state_sha=real.fingerprint(z['history']),mit_sha=real.fingerprint(z['mit']))

def worker(job):
    case,lag=job
    if case is None:
        r,a,_=ref.source('D12')
        key='D1'
        segments=[('D'+x['pulse'],int(x['start_ns']),int(x['stop_ns'])) for x in real.load_rows(lat.INDEX/'脉冲.csv')
                  if x['clip']=='D' and int(x['pulse']) in (7,8,9,10)]
    else:
        key,on,off,r,a,*_=case
        segments=[(key,on,off)]
    z,previous,n=forecast(key,r,a,lag)
    print(key,lag,n,flush=True)
    return [evaluate(name,lag,r,a,z,previous,n,on,off) for name,on,off in segments]

def run(folder,dest,n):
    choice=json.loads((folder/'冻结.json').read_text())
    require(choice['fit_sha']==sha(folder/'标定.csv') and choice['choice']==2,'fixed trial')
    baseline={r['key']:r for r in real.load_rows(folder/'预测.csv')}
    inputs=[None]+[extract(*j) for j in records()[0]]
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(worker,[(k,d) for k in inputs for d in (0,2,5.5)]))
    rows=[r for block in results for r in block]
    for x in rows:
        saved=baseline['D1' if x['clip'].startswith('D') else x['clip']]
        require(int(saved['previous'])==x['seed_ns']<int(saved['start'])<x['on_ns'],'seed')
        require(x['lag'] or (x['state_sha']==saved['state'] and x['mit_sha']==saved['mit']),'changed base')
    dest.mkdir(exist_ok=False)
    output(dest,'整段',rows)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
