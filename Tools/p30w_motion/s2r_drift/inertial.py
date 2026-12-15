"""Separate evidence path using only specific force, orientation and the stop observer."""
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,math
import numpy as np
from s2r_traction.speed import rotate
from . import run as m,imu
from .run import sha,write,require,load,g,sim,watch

SLICES=[(21513,50861),(50862,80210)]
NOISE=None


def idle(file):
    with np.load(file) as z:
        t=z['raw_imu_send_ns']
        measured=z['raw_imu']
        u=z['send_ns']
        dq=z['dq']
    groups=[]
    report=[]
    for lo,hi in SLICES:
        raw=measured[lo:hi]
        dt=np.diff(t[lo:hi])*1.e-9
        require(np.max(abs(dq[np.clip(u.searchsorted(t[lo:hi]),0,len(u)-1)]))<.05 and
            np.linalg.norm(raw[:,3:6],axis=1).max()<.03 and np.max(abs(dt-.005))<.0002,'idle input')
        a=np.einsum('ijk,ik->ij',rotate(raw[:,6:]),raw[:,:3])[:,:2]
        co=np.vstack([np.zeros(2),np.cumsum(a,axis=0)])*.005
        packet=a.reshape(-1,4,2).mean(1)
        groups.append(packet)
        report.append(dict(first=lo,exclusive=hi,count=len(raw),dt_min_ms=dt.min()*1000,
            dt_max_ms=dt.max()*1000,max_dv_400_ms=np.linalg.norm(co[80:]-co[:-80],axis=1).max()))
    return np.vstack(groups),report


def grid():
    for trial in ('common','common_slow','normal','bias','bias_clean'):
        for i in (range(81,91) if trial=='normal' else (81,82,84)):
            for dynamics in ('sr9','fit1'):
                yield f'P{i}','DW' if i<=84 else 'D',dynamics,trial


def once(job):
    root,cam,site,surface,model,trial=job
    folder=root/trial
    case='normal' if trial in ('normal','bias_clean') else 'common'
    acc=imu.Motion()
    zero=True
    timeline=[]
    decision=None
    interval=np.empty((40,7))
    count=0
    original=g.mj.mj_step
    sensor_index=None
    def instrument(model_,data):
        nonlocal count,sensor_index
        original(model_,data)
        if sensor_index is None:
            sensor_index=np.r_[model_.sensor('body-orientation').adr[0]+np.array([1,2,3,0]),
                     model_.sensor('body-linear-acceleration').adr[0]+np.arange(3)]
        interval[count%40]=data.sensordata[sensor_index]
        count+=1

    class Wheels(watch.Bounded):
        def apply(self,c,q,v,u):
            nonlocal zero
            zero=bool(abs(c).max()<=1.e-10)
            return super().apply(c,q,v,u)

    class IMU(sim.Sensors):
        def update(self,t,w,monitor,goal,trigger):
            nonlocal decision
            require(count==(t+3200)*2 and count%40==0,'IMU time')
            world=np.einsum('ijk,ik->ij',rotate(interval[:,:4]),interval[:,4:]).mean(0)
            i=count//40-1
            bias=-9.81*math.sin(math.radians(.35)) if trial.startswith('bias') else 0.
            value=world[:2]+NOISE[i]+[bias,0]
            active=bool(zero and monitor.stop and not monitor.fault)
            alarm=acc.tick(t,active,value)
            if alarm and decision is None:
                decision=t
                monitor.trip(alarm)
            timeline.append([t,active,*world,*NOISE[i],bias,acc.speed if acc.speed is not None else -1.,bool(alarm)])
            return super().update(t,w,monitor,goal,trigger)

    with ExitStack() as stack:
        for module,name,replacement in ((sim,'Sensors',IMU),(g.mj,'mj_step',instrument),(watch,'Bounded',Wheels)):
            stack.enter_context(patch.object(module,name,replacement))
        if trial=='common_slow':stack.enter_context(patch.dict(m.MATERIAL,{'common':(.04,2000)}))
        r=m.run((folder,cam,site,surface,model,case,'bounded'))
    f=folder/r['folder']
    with (f/'inertial.npz').open('xb') as data:
        np.savez_compressed(data,measure=timeline,columns=['ms','engaged','x','y','z','idle_x','idle_y','bias','velocity_change','veto'])
    require(np.isfinite(timeline).all() and len(timeline)<len(NOISE),'sensor')
    result=dict(trial=trial,ms=decision,peak=float(np.max(np.asarray(timeline)[:,8])),
           digest=sha(f/'inertial.npz'),row=r)
    print('imu',trial,site,model,decision,r['onset'],r['reason'],result['peak'],flush=True)
    return result


def main(data,source,cam,out):
    global NOISE
    g.d.offline()
    NOISE,evidence=idle(data)
    m.parent.route.original(cam)
    maps=load(source/'全部地图.json')
    require(sha(source/'SHA256SUMS')==m.OLD,'layout source')
    jobs=list(grid())
    require(len(jobs)==len(set(jobs))==44,'matrix')
    out.mkdir()
    write(out/'冻结.json',dict(source=sha(data),idle=evidence,grid=jobs,design=sha(m.park.TEST/'inertial.md'),
               code={p.name:sha(p) for p in [Path(__file__),Path(imu.__file__),Path(m.__file__),Path(watch.__file__)]}))
    for site,surface,dynamics,trial in jobs:
        case='normal' if trial in ('normal','bias_clean') else 'common'
        folder=out/trial/case/'bounded'
        (folder/surface/'ramp').mkdir(parents=True,exist_ok=True)
        if not (folder/'地图.json').exists():write(folder/'地图.json',{k:v for k,v in maps.items() if k>='P81'})
    with ProcessPoolExecutor(9) as pool:rows=list(pool.map(once,[(out,cam,*j) for j in jobs]))
    write(out/'结果.json',rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
