"""Frozen SR9 stand policy, from before the first wheel hold sample. Four historical turns."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_horizon import tail as prev
from s2r_horizon.tail import p,ids,read,csv_out,m,require,yaw
from . import brake as b

MS=1_000_000
METHODS=('predict','zero_offset','first','hold','replay')
DT=20*MS


def world():
    # A fixed artificial clock avoids constructing this object from any part of the trial.
    dummy={'cmd':np.zeros((1600,3)),'cmd_board_ns':np.arange(1600)*10*MS}
    e=p.independent(dummy,5_000_000_000+np.arange(100)*DT,1450,[1.,0.,0.,0.,.59])
    require(e.world.model.opt.timestep==.0005 and e.delay[:,0].tolist()==[8]*4+[0]*12,'SR9')
    return e


def start(raw,names,order,eng,j,method,n):
    ts=raw['target_board_ns'];at=int(ts[j]);u=raw['target']
    history=b.prefix(raw,at)
    delay=eng.delay[:,0]
    w=eng.world
    if method=='replay':
        d,meta=b.lift(w,history,at,order,names,-.003)
        tape=u[:,order,:6][ids(ts,at,delay,n),np.arange(16)]
        v,clip=prev.fork(eng,d,tape)
        return v,tape,np.array([],dtype=int),clip,meta
    require(method in METHODS,'arm')
    first=u[j,order,:6] if method in ('first','hold') else None
    values=b.forecast(w,history,at,order,names,0. if method=='zero_offset' else -.003,
                      delay,n,first,method=='hold')
    if method=='predict':
        # Independently cut each raw stream. Keep only trigger time, discard all target content there.
        frozen={}
        for key in ('imu','state','target'):
            times=raw[key+'_board_ns'];idx=np.flatnonzero(times<at)
            frozen[key+'_board_ns']=times[idx]
            frozen[key]=raw[key][idx]
        check=b.forecast(w,frozen,at,order,names,-.003,delay,n)
        require(all(np.array_equal(a,z) for a,z in zip(values[:4],check[:4])) and values[4]==check[4],
                'prefix mismatch')
    return values


def tilt(v):
    frame=v[:,3:7]
    return np.rad2deg(np.arccos(np.clip(1-2*(frame[:,1]**2+frame[:,2]**2),-1,1)))


def hazard(v,clip):
    lean=tilt(v)
    return dict(peak_tilt=lean.max(),min_z=v[:,2].min(),unstable=int(lean.max()>45 or v[:,2].min()<.25),
                clipped_ticks=clip)


def group_switch(batch,o,inputs,out,rows):
    # Rebuild unchanged solver and SR9. Check each hard cut against the previous records.
    raw,y,lag,fp,actual,imu,_=p.read(inputs,batch)
    source=o/'原厂策略闭环/步态分解01/闭环'/(batch+'_sr9.npz')
    a=o/'视觉/跨步复核01/余转互换'
    records=[r for r in read(a/'互换.csv') if r['batch']==batch]
    with np.load(source) as z:z=dict(z)
    t=z['board']; order=np.array([list(z['joint_names']).index(a) for a in z['axis_names']])
    eng=p.independent(p.policy_closed.bare(raw),t,lag,z['params'])
    tape,saved=prev.capture(eng,z,{int(x['k']) for x in records})
    results=[];data={}
    with np.load(a/(batch+'.npz')) as ref:
        for r in records:
            event=int(r['event']);lead=int(r['lead_ms']);g=r['group']
            k,i,j=map(int,[r['k'],r['a'],r['b']])
            pair=[f for f in rows if int(f['event'])==event]
            key='e%d_p%d_'%(event,lead)
            factory=ref[key+'factory'];real=ref[key+'measured']
            time=t[k:j+1]
            require(np.array_equal(factory,tape[40*k:40*j]) and np.array_equal(ref[key+'start'],time),'previous')
            for length in (0,200):
                cmd=(prev.blend(factory,real,g) if not length else b.smooth(factory,real,g,2*length))
                v,clip=prev.fork(eng,saved[k],cmd)
                if length==0:require(np.array_equal(v,ref[key+g]),'hard replay')
                else:data[key+g]=v
                turns=prev.monitor(time,v,pair)
                resid=p.project(v[i-k:],np.argsort(order))-actual[i:j+1]
                results.append(dict(batch=batch,event=event,lead_ms=lead,axes=g,ramp_ms=length,
                    imu=float(r['observed']),visual=float(r['camera']),turn=turns.mean(),
                    imu_mae=np.mean(abs(turns-np.array([float(f['imu']) for f in pair]))),
                    leg_rmse=rms(resid[:,p.LEGS]),wheel_rmse=rms(resid[:,p.WHEELS]),
                    added_jump_rad=np.max(abs(cmd[0,:12,0]-factory[0,:12,0])),
                    peak_step_rad=np.max(abs(np.diff(cmd[:,:12,0],axis=0))),**hazard(v,clip)))
    with (out/(batch+'_smooth.npz')).open('xb') as f:np.savez_compressed(f,**data)
    return results


def rms(x):return np.sqrt(np.mean(x*x))


def truth(raw,t,order):
    def take(key,age):
        times=raw[key+'_board_ns']; ix=times.searchsorted(t,'right')-1
        require(ix.min()>=0 and (t-times[ix]).max()<=age and
                np.diff(times[ix[0]:ix[-1]+1]).max()<=age,'reference gap')
        return raw[key][ix]
    st=take('state',4*MS)[:,order]
    require((st[:,:,5]==4096).all() and (st[:,:,6]==0).all(),'reference fault')
    imu=take('imu',10*MS)
    state=np.column_stack([st[:,:12,0],st[:,12:,1]])
    return state,imu,take('target',4*MS)[:,order,:6]


def per_window(key,t,x,imu,v,out,axes,names):
    joints=np.column_stack([v[:,10:22],v[:,38:42]])
    angle=lambda q:np.rad2deg(yaw(q)-yaw(q)[0])
    ref=angle(imu[:,6:10]);pred=angle(v[:,[4,5,6,3]])
    d=joints-x
    rate=v[:,7:10]-imu[:,3:6]
    g=np.stack([b.gravity(q) for q in v[:,3:7]])
    h=np.stack([b.gravity(q/np.linalg.norm(q)) for q in imu[:,[9,6,7,8]]])
    lean=np.rad2deg(np.arccos(np.clip((g*h).sum(1),-1,1)))
    for ms in [200,1000]:
        use=ms//20+1
        if use>len(x):continue
        ix=slice(1,use)
        for i,name in enumerate(names):
            axes.append(dict(**key,ms=ms,axis=name,unit='rad' if i<12 else 'rad/s',
                             rmse=rms(d[ix,i]),worst=np.max(abs(d[ix,i]))))
        out.append(dict(**key,ms=ms,imu=ref[use-1],pred=pred[use-1],error=pred[use-1]-ref[use-1],
            yaw_rmse=rms(ref[ix]-pred[ix]),tilt_rmse=rms(lean[ix]),leg_rmse=rms(d[ix,:12]),
            wheel_rmse=rms(d[ix,12:]),gyro_x=rms(rate[ix,0]),gyro_y=rms(rate[ix,1]),gyro_z=rms(rate[ix,2])))


def task(job):
    inputs,o,out,batch=job
    raw,y,lag,fp,actual,imu,_=p.read(inputs,batch)
    d=o/'视觉/转向约束01'/batch/'逐侧.csv'
    rows=[r for r in read(d) if r['phase']=='tail']
    sr=o/'原厂策略闭环/步态分解01/闭环'/(batch+'_sr9.npz')
    with np.load(sr) as z:names=list(z['axis_names'])
    order=np.array([list(raw['joint_names']).index(s) for s in names])
    ts=raw['target_board_ns'];u=raw['target']
    events=b.triggers(ts,u);eng=world()
    data={};summary=[];windows=[];axes=[]
    for e in sorted(set(int(r['event']) for r in rows)):
        pair=sorted([r for r in rows if int(r['event'])==e],key=lambda f:f['camera'])
        require([r['camera'] for r in pair]==['video0','video2'],'cameras')
        left=min(int(r['t0']) for r in pair);right=max(int(r['t1']) for r in pair)
        j,=[j for j in events if 0<=left-ts[j]<=500*MS]
        at=int(ts[j])
        # 600 ms and 1.3 s planned horizons. Censor before the next real walk.
        n=40*(30 if e==1 else 65)
        k=np.flatnonzero(u[j:,3,4]==3)
        next_walk=int(ts[j+k[0]]-at) if len(k) else None
        if next_walk:n=min(n,40*((next_walk-1)//DT))
        t=at+np.arange(n//40+1)*DT
        require(right<=t[-1] and (u[j:ts.searchsorted(t[-1]),3::4,4]==5.).all(),'tail coverage')
        x,im,real=truth(raw,t,order)
        key='e%d_'%e
        data.update({key+'time':t,key+'truth':x,key+'imu':im,key+'real':real})
        for method in METHODS:
            v,ctrl,contacts,clipped,info=start(raw,names,order,eng,j,method,n)
            angles=prev.monitor(t,v,pair)
            gyro=np.array([float(r['imu']) for r in pair]);cam=np.array([float(r['angle']) for r in pair])
            ident=dict(batch=batch,event=e,method=method)
            per_window(ident,t,x,im,v,windows,axes,names)
            data[key+method]=v;data[key+method+'_mit']=ctrl;data[key+method+'_contacts']=contacts
            summary.append(dict(**ident,start_ns=at,horizon_ms=n//2,next_walk_ns=next_walk,
                 from_ms=(left-at)/MS,to_ms=(right-at)/MS,imu=gyro.mean(),visual=cam.mean(),
                 sr9=np.mean([float(r['sr9']) for r in pair]),turn=angles.mean(),
                 camera0=angles[0],camera2=angles[1],imu_mae=np.mean(abs(angles-gyro)),
                 vis_mae=np.mean(abs(angles-cam)),**info,**hazard(v,clipped)))
    with (out/(batch+'.npz')).open('xb') as f:np.savez_compressed(f,axis_names=names,**data)
    cuts=group_switch(batch,o,inputs,out,rows)
    return summary,windows,axes,cuts,dict(batch=batch,input=m.sha(sr),camera=m.sha(d),trace=m.sha(out/(batch+'.npz')),
         switches=m.sha(o/'视觉/跨步复核01/余转互换'/(batch+'.npz')))


def main(inputs,o,out):
    out.mkdir()
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(task,[(inputs,o,out,k) for k in ['D1','D2']]))
    for i,(tag,n) in enumerate([('收尾',20),('分窗',35),('逐轴',560),('过渡',192)]):
        rows=[q for r in results for q in r[i]]
        require(len(rows)==n,tag)
        csv_out(out/(tag+'.csv'),rows)
    m.write(out/'输入.json',dict(source=m.sha(inputs[1]),records=[r[-1] for r in results],
                              program=[m.sha(Path(k)) for k in [__file__,b.__file__,prev.__file__]]))

if __name__=='__main__':main(tuple(map(Path,sys.argv[1:-2])),*map(Path,sys.argv[-2:]))
