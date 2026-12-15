"""Relative pose scores and onset diagnostics, all timestamps on the board."""
import numpy as np
from s2r_crossdepth.phase_run import roll,sample,STEP,real,require
from .cadence import MS,extract,mark,paired,counter,edge,turn_rate

def relative(q):
    u=np.degrees(roll.score.yaw(q))
    return u-u[0]

def assess(clip,on,off,r,names,grid,z):
    ix=[list(r['joint_names']).index(k) for k in names]
    t=r['raw_imu_send_ns']
    sl=slice(t.searchsorted(on),t.searchsorted(off+200*MS))
    t=t[sl]
    x=r['raw_imu'][sl]
    raw=x[:,6:10]
    s=extract(t,x)
    require(np.all(s['good']),'IMU clock')
    mask=s['flag']!=0
    ok=paired(s)
    adjusted=mark(s)
    valid=np.isfinite(adjusted)
    target=s['w'].copy()
    i=np.flatnonzero(ok)
    wt=s['w']*s['dt']
    target[i]=(wt[i]+wt[i-1])/(s['dt'][i]+s['dt'][i-1])
    real_y=relative(raw)
    decoded=counter(t,x,s['flag'])
    alt=counter(t,x,s['slow'])
    def rms(y):return real.rms(y) if len(y) else None
    clock=dict(clip=clip,start=on,stop=off,n=len(t)-1,flags=int(mask.sum()),slow=int((s['slow']!=0).sum()),
        pulse=int(mask[t[1:]<off].sum()),merge=len(i),reject=int((~valid).sum()),
        raw=rms(s['raw']-s['w']),common_raw=rms((s['raw']-s['w'])[valid]),
        common_after=rms((adjusted-s['w'])[valid]),aligned_after=rms((adjusted-target)[valid]),
        merged_raw=rms((s['raw']-s['w'])[ok]),merged_after=rms((adjusted-target)[ok]),
        first_ms=(t[1:][mask][0]-on)/MS if mask.any() else None,
        last_ms=(t[1:][mask][-1]-on)/MS if mask.any() else None)
    sensor=[('gyro',t,x[:,5],.4),('quaternion',t[1:],s['raw'],.4),('causal',t[1:],adjusted,.4)]
    def info(k,a,b):
        v=r[a][:,ix[-4:]]
        return k,r[b],turn_rate(v[:,:,1] if v.ndim==3 else v),.4
    sensor.extend([info('MIT','raw_target','raw_target_send_ns'),info('feedback','dq','send_ns')])
    cmd_t=r['cmd_t']
    cmd=r['cmd'][:,2]
    sign=int(np.sign(cmd[cmd_t.searchsorted(on)]))
    require(sign!=0,'direction')
    sensor.append(('SE2',cmd_t,cmd,0.))
    pad_ms=None
    if 'pad_t' in r:
        pad_t=r['pad_t']
        pad=r['pad'][:,2]
        j=pad_t.searchsorted(on,'right')-1
        require(j>0 and pad[j-1]==0 and pad[j]==cmd[cmd_t.searchsorted(on)] and on-pad_t[j]<65*MS,'pad event')
        pad_ms=(on-pad_t[j])/MS
        sensor.append(('pad',pad_t,pad,0.))
    sim=None
    challenge=[]
    if z is not None:
        y=sample(grid,z['history'],t,STEP)
        sim=y[:,[4,5,6,3]]
        predicted=np.c_[np.zeros((len(t),3)),y[:,7:10],sim]
        ssim=extract(t,predicted)
        require(ssim['good'].all(),'simulation clock')
        # Identical right edges for each estimator. Compare against a separate rollout
        # rather than just the board gyro that defined the flags.
        for scope,sel in [('all',valid),('pair',ok)]:
            expected=ssim['w']
            challenge.append(dict(clip=clip,scope=scope,n=int(sel.sum()),
                 raw=rms((s['raw']-expected)[sel]),after=rms((adjusted-expected)[sel]),
                 gyro=rms((s['w']-expected)[sel]),baseline=rms((s['raw']-s['w'])[sel])))
        clock['sim_flags']=int(np.sum(ssim['flag']!=0))
        clock['sim_raw']=rms(ssim['raw']-ssim['w'])
        sensor.extend([('sim_gyro',t,y[:,9],.4),('sim_quaternion',t[1:],ssim['raw'],.4)])
        jt=r['send_ns']
        jt=jt[(jt>=on)&(jt<off)]
        sensor.append(('sim_feedback',jt,turn_rate(sample(grid,z['history'],jt,STEP)[:,38:]),.4))
    else:clock.update(sim_flags=None,sim_raw=None)
    att=[]
    for key,q in [('raw',raw),('gyro_sub',decoded),('low_sub',alt)]:
        y=relative(q)
        incl=roll.score.old.inclination(q,raw)
        hold=dict(clip=clip,method=key,real_deg=y[-1],sim_deg=None,delta_deg=y[-1]-real_y[-1],
                  peak_deg=np.max(abs(y-real_y)),peak_tilt_deg=np.max(abs(incl)),
                  yaw_rmse=None,tilt_rmse=None)
        if sim is not None:
            hold.update(sim_deg=relative(sim)[-1],yaw_rmse=rms(relative(sim)-y),
                        tilt_rmse=rms(roll.score.old.inclination(q,sim)))
        att.append(hold)
    latency=[]
    direction=[]
    for k,st,v,threshold in sensor:
        phase=(st>=on)&(st<off)
        stamp=st[phase]
        sig=v[phase]
        first=edge(sig,sign,threshold)
        if k=='pad':
            when=-pad_ms
            confirm=None
        elif first:
            when,confirm=[(stamp[j]-on)/MS for j in first]
        else:when=confirm=None
        latency.append(dict(clip=clip,signal=k,sign=sign,threshold=threshold,first_ms=when,
                            confirmed_ms=confirm,pad_to_cmd_ms=pad_ms))
        b=sig[stamp>=on+500*MS]*sign
        direction.append(dict(clip=clip,signal=k,n=len(b),valid=np.isfinite(b).sum(),
                  aligned=(b>threshold).sum(),opposed=(b< -threshold).sum(),
                  quiet=(abs(b)<=threshold).sum(),signed_mean=np.nanmean(b)))
    return clock,att,latency,direction,challenge
