"""Independent signal checks. No truth or fitting is fed to the simulated plant."""
from pathlib import Path
import json
import numpy as np
from s2r_station import lateral_run as lat
from s2r_station.lateral_run import sim,real,sha,src,require,NAMES,MS,fingerprint
from s2r_still.real import rms
from .encoder_math import effort_input,angular_windows,position_usable

HERE=real.ROOT/'unit_tests/task_p30w_s2r_wheelhold/encoder'
REF={'全段.csv':'5558715e76797b2ed537a28797f74544a8758ae466747997ae4112cb3dae6040',
     '响应.csv':'9e6fd21b2804c1c3d8aeaf7a4b2652bab6a387a1d7386f52afc55ff9899614d2'}
WH=tuple(src.NAMES[3::4])
TRAIN=NAMES[:2]
GRID=(0,2,4,5,6,8,10,20,50,80,120)
SHIFTS=(-80,-60,-40,-25,-10,-5,-2,-1,1,2,5,10,25,40,60,80)

def batch(names):
    data,raw=lat.load()
    _,_,template,_=sim.archive('CL2')
    for name,pin in REF.items():require(sha(lat.HERE/'正式'/name)==pin,'reference')
    clips={}
    for row in real.load_rows(lat.INDEX/'脉冲.csv'):
        name=row['clip']
        if name not in names:continue
        require(name not in clips,'duplicates')
        r,a,_=lat.extract(data,row,template,2620)
        on,off,enter=[int(row[k]) for k in ('start_ns','stop_ns','enter_ns')]
        t=r['send_ns'];mt=r['raw_target_send_ns'];mit=r['raw_target'][:,3::4]
        v=r['dq'][:,3::4];q=r['q'][:,3::4];eff=r['state'][:,3::4,2]
        pre=(mt>=on-500*MS)&(mt<enter)
        post=(mt>=enter)&(mt<off)
        require(not mit[pre,:,1].any() and (mit[pre,:,4]==5.).all() and (mit[post,:,4]==3.).all() and
                not mit[pre|post,:,3].any(),'unexpected targets')
        require(tuple(r['joint_names'][3::4])==WH and all((np.diff(k)>0).all() and np.diff(k).max()<=4*MS for k in (t,mt)),'clock')
        require(np.isfinite(mit).all() and np.isfinite([q,v,eff]).all(),'measurement')
        keep=(t>=on-500*MS)&(t<off+500*MS)
        clips[name]=dict(r=r,a=a,on=on,off=off,enter=enter,mt=mt,mit=mit,t=t,v=v,q=q,e=eff,keep=keep)
    times=sorted((x['on']-500*MS,x['off']+500*MS) for x in clips.values())
    require(all(a[1]<b[0] for a,b in zip(times,times[1:])) and set(clips)==set(names),'split')
    return clips,raw

def inputs(c,i,lag=5,shift=0):
    return effort_input(c['t'],c['mt'],c['mit'],c['v'],i,lag,shift)

def cruise(c):
    return np.flatnonzero((c['t']>=c['on']+400*MS)&(c['t']<c['off']-100*MS))

def fit(out):
    clips,raw=batch(TRAIN)
    dx,dy=[],[]
    levels=[]
    for name in TRAIN:
        c=clips[name]
        i=cruise(c)
        dx.append(inputs(c,i));dy.append(c['e'][i])
        levels.extend(np.unique(abs(c['v'][c['keep']])).tolist())
    x=np.concatenate(dx);y=np.concatenate(dy)
    scale=(x*y).sum()/(x*x).sum()
    step=min(k for k in levels if k>0)
    require(.001<step<.005 and np.all(np.mod(levels,step)==0),'grid')
    real.save(out,dict(train=TRAIN,check=NAMES[2:],step=step,scale=scale,lag_ms=5,shift=0,points=x.size,
              fit_rmse=rms(y-scale*x),input_sha=fingerprint(x,y),plan=sha(HERE/'plan.md'),
              files={f.name:sha(f) for f in (Path(__file__),Path(__file__).with_name('encoder_math.py'))}))

def summary(clip,c,pin,signals,sweep):
    t=c['t'];v=c['v'];q=c['q'];eff=c['e'];k=c['keep'];on=c['on']
    idle=k&(t<on)
    require(np.all(np.mod(v[k],pin['step'])==0),'grid not reproduced')
    for j,axis in enumerate(WH):
        pos=q[k,j];vel=v[k,j]
        signals.append(dict(clip=clip,axis=axis,frames=k.sum(),clock_min_ms=np.diff(t[k]).min()/MS,
                clock_max_ms=np.diff(t[k]).max()/MS,clock_med_ms=np.median(np.diff(t[k]))/MS,
                q_min=pos.min(),q_max=pos.max(),levels=len(np.unique(pos)),usable=int(position_usable(pos)),
                v_zeros=int((vel==0).sum()),speed_levels=len(np.unique(vel)),v_peak=max(abs(vel)),
                idle_v_peak=abs(v[idle,j]).max(),idle_v_median=np.median(v[idle,j]),
                speed_path_rad=np.trapz(abs(vel),(t[k]-t[k][0])/1e9),effort_peak=abs(eff[k,j]).max()))
    for phase,i in [('KD5',np.flatnonzero((t>=on)&(t<c['enter']))),('KD3',cruise(c))]:
        for delay,shift in [(lag,0) for lag in GRID]+[(5,n) for n in SHIFTS]:
            a=inputs(c,i,delay,shift)
            b=eff[i]
            sweep.append(dict(clip=clip,phase=phase,mit_lag_ms=delay,dq_shift=shift,
                dq_time_ms=np.median(t[i+shift]-t[i])/MS,points=a.size,effort_rms=rms(b),pred_rms=rms(a*pin['scale']),
                error=rms(a*pin['scale']-b),error_unscaled=rms(a-b),
                diagnostic_slope=float((a*b).sum()/(a*a).sum())))

def historical(folder):
    _,r,a,_=sim.archive('D12')
    start,last=a['t'][[0,-1]]
    k=(r['send_ns']>=start)&(r['send_ns']<=last)
    t=r['send_ns'][k];q=r['q'][k,3::4];v=r['dq'][k,3::4]
    require(tuple(r['joint_names'][3::4])==WH and np.diff(t).max()<=4*MS,'clock or order')
    out=[]
    for idx,axis in enumerate(WH):
        estimates=angular_windows(t,q[:,idx],v[:,idx],range(-80,81))
        require(len(estimates)==161,'D12 not comparable')
        for shift,(count,err,time,signal) in estimates.items():
            out.append(dict(axis=axis,shift=shift,shift_ms=time,samples=len(t),windows=count,
                 q_min=q[:,idx].min(),q_max=q[:,idx].max(),edge_fraction=(abs(q[:,idx])>=12.49).mean(),
                 rms_q_rate=signal,velocity_rmse=err))
    real.table(folder/'D12角速.csv',out)
    return dict(name='D12',start_ns=t[0],last_ns=t[-1],packets=len(t),data_sha=fingerprint(t,q,v))
