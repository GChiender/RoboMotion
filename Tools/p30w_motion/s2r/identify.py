"""Fit only pair one. Pair two and historical steps are evaluated after freezing."""
from pathlib import Path
import hashlib, json, sys, gzip
import numpy as np
from . import clock, yaw, history, fit, DT, NS, K
SHA="3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc"

def group(data,i):
    edges=data['turn_command_board_ns'][2*i:2*i+2]
    start=edges[0,0]-200_000_000
    end=edges[1,1]+1_500_000_000
    times=np.arange(start,end,20_000_000,dtype=np.int64)
    def window(name,limit):
        a=data[name+'_board_ns']
        sl=slice(max(a.searchsorted(start)-1,0),a.searchsorted(end)+1)
        b=a[sl]; v=data[name][sl]
        clock(b,limit)
        if b[0]>start or b[-1]<times[-1] or not np.isfinite(v).all():
            raise ValueError(name+' missing')
        return b,v
    t,z=window('imu',10)
    u,cmd=window('cmd',100)
    window('target',4);window('state',4)
    if np.any(cmd[:,:2]):raise ValueError('translation in yaw window')
    return sample(t,z,u,cmd[:,2],times,edges)

def sample(t,z,u,cmd,times,edges):
    grid=times-times[0]; dt=t-times[0]
    angle=np.interp(grid,dt,yaw(z[:,6:10]))
    rate=np.interp(grid,dt,z[:,5])
    speed=cmd[np.searchsorted(u,times,side='right')-1]
    return dict(board=times,angle=angle-angle[0],rate=rate,command=speed,edges=edges)

def score(ref,rate,angle):
    err=np.degrees(angle-ref['angle'])
    dr=rate-ref['rate']
    y=ref['board']
    events=[]
    for a,b in ref['edges']:
        move=(y>=a)&(y<b)
        sign=np.sign(np.median(ref['command'][move]))
        def onset(v):
            valid=np.convolve((move&(sign*v>.045)).astype(int),np.ones(3,dtype=int),'valid')
            ids=np.flatnonzero(valid==3)
            return float((y[ids[0]]-a)/1e6) if len(ids) else None
        events.append(dict(sign=int(sign),observed_coarse_ms=onset(ref['rate']),estimated_coarse_ms=onset(rate),
                           mean_rate_real=float(ref['rate'][move].mean()),mean_rate_sim=float(rate[move].mean()),
                           angle_error_at_release_deg=float(err[y.searchsorted(b)])))
    return dict(yaw_rmse_deg=float(np.sqrt(np.mean(err**2))),yaw_peak_error_deg=float(max(abs(err))),
                final_error_deg=float(np.median(err[-25:])),gyro_z_rmse_rad_s=float(np.mean(dr**2)**.5),
                gyro_z_bias=float(dr.mean()),events=events,delay_4ms_verified=False)

def eval_model(d,coef):
    u=d['command']
    fixed=u*1.3
    tuned=history(u)@coef
    gain=np.where(u>=0,coef[:K].sum(),coef[K:].sum())*u
    result={}
    for name,r in [('direct',fixed),('gain_only',gain),('fitted',tuned)]:
        angle=np.cumsum(r)*DT
        result[name]=score(d,r,angle)
        d[name+'_rate']=r;d[name+'_angle']=angle
    return result

def old(path):
    from auto_action_sdk import CODEC
    sys.path.insert(0,str(CODEC))
    from latentos.codec import ImuData
    uv=[]
    with gzip.open(path/'arbitrated_se2.jsonl.gz') as f:
        for l in f:
            v=json.loads(l)
            uv.append((v['send_time_ns'],v['yaw']))
    t=[];z=[]
    with gzip.open(path/'raw.jsonl.gz') as f:
        for line in f:
            if b'latentos/imu' not in line: continue
            m=ImuData.decode(bytes.fromhex(json.loads(line)[3]))
            t.append(m.send_time_ns)
            z.append([getattr(obj,c) for obj,keys in [(m.acceleration,'xyz'),(m.angular_velocity,'xyz'),(m.quaternion,'xyzw')] for c in keys])
    u=np.array([v[0] for v in uv]);cmd=np.array([v[1] for v in uv]);t=np.array(t)
    idx=np.flatnonzero(cmd)
    a,b=u[idx[0]],u[idx[-1]+1]
    grid=np.arange(a-200_000_000,min(b+1_500_000_000,t[-1],u[-1]),20_000_000,dtype=np.int64)
    if grid[0]<max(t[0],u[0]) or grid[-1]<b+500_000_000:raise ValueError('short')
    for stamps,lim in [(t,10),(u,100)]:
        clock(stamps[stamps.searchsorted(grid[0])-1:stamps.searchsorted(grid[-1])+1],lim)
    return sample(t,np.array(z),u,cmd,grid,np.array([[a,b]]))

def write(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)

def run(path,out,prev):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('unregistered data')
    d=np.load(path,allow_pickle=False)
    train=group(d,0)
    coef=fit(train['command'],train['rate'],train['angle'])
    card=dict(inputs_sha256=SHA,train='first pair only',train_range_ns=train['board'][[0,-1]].tolist(),
              dt=DT,taps_per_direction=K,positive=coef[:K].tolist(),negative=coef[K:].tolist(),
              mapping='selected SE2 yaw to gyro-z',delay_gate=False)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'model.json',card)
    frozen=hashlib.sha256((out/'model.json').read_bytes()).hexdigest()
    val=group(d,1)
    assert train['board'][-1]<val['board'][0]
    res=dict(model_sha256=frozen,first=eval_model(train,coef),second=eval_model(val,coef))
    for name,seq in [('first',train),('second',val)]:np.savez_compressed(out/(name+'.npz'),**seq)
    for name in ['原地右转60度_001','原地右转60度_002','原地左转60度_002','原地左转60度_003']:
        try:
            sample=old(prev/'自动补录'/name/'data')
            res[name]=eval_model(sample,coef)
        except (OSError,ValueError) as ex:res[name]={'unavailable':str(ex)}
    write(out/'metrics.json',res)
    print('DC gains',coef[:K].sum(),coef[K:].sum())
    for k,m in list(res.items())[1:]:
        print(k,{n:(round(v['yaw_rmse_deg'],3),round(v['gyro_z_rmse_rad_s'],4),round(v['final_error_deg'],2)) if isinstance(v,dict) else v for n,v in m.items()})

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
