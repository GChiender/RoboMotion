"""Frozen raw-B diagnostic of joint speed, effort readout and model contact."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import json,sys
import numpy as np
import mujoco as mj
from s2r_firstdiv.closed import prepare,construct,STEP,arm_tape,ref,digest,read,sha,dump
from s2r_floorframe.clock_b import PINS
from s2r_transfer import sessions as src
from s2r_hipphase.plant_math import sample
from s2r_support.output_run import LOCK,PIN as OUTPUT
from s2r_support.torque_audit import stream
from .effort_math import select,drive,MS,rms,require
from .effort_plant import request,integrate,ARMS,TIMES,GROUPS,portion

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_legspeed/effort'
OLD=ROOT/'unit_tests/task_p30w_s2r_firstdiv/main'
PIN='2467127750636a4cb786f69b5b6d32a1e26cfc6e1f58e285c03f272d76f65077'
RATIO=np.repeat([1.,1.,1.,.5],4)
CLIPS=('B02','B03','B04','B05')
PARTS=('drive','contact','other','free')
PRES=('state','age','read')
DIRECTIONS=('FL','FR','RL','RR')
KEYS=['原点','相位','基线力矩','力矩通道','力学','接地','轨迹','分轴','迹线','采样']
METRICS=('hip_v','thigh_v','calf_v','leg_v','wheel','hip','leg8','gyro','tilt','act_r','act_pd','peakN')

def output_history(x,j):
    start=j[0]-64
    while np.array_equal(x.j[start+64,:12],x.j[start+63,:12]):
        start-=1
    require(start>0,'history support')
    part=slice(start,j[-1]+1)
    tx=(x.tx>x.jt[start]-20*MS)&(x.tx<=x.jt[j[-1]])
    cfg=json.loads(LOCK.read_text())['model']['history']
    return stream(x.jt[part],x.r['state'][part,:,:2],x.tx[tx],x.r['raw_target'][tx,:,:6],cfg)[-len(j):,x.perm]

def field(rows,label,x,b,g,t,u):
    j,k=sample(x.jt,b,b+480*MS,g)
    t0=x.jt[j]
    state=x.j[j]
    obs=x.r['tau'][j][:,x.perm]
    np.testing.assert_array_equal(obs,x.r['state'][j][:,x.perm,2])
    require(not x.r['err_num'][j].any() and np.all(x.r['state_num'][j]==4096),'motor status')
    predictions={}
    for half in range(17):
        idx=select(t,t0,half*STEP)
        pd=drive(u[idx],state[:,:,0],state[:,:,1])
        predictions[half]=pd
        for n,name in enumerate(GROUPS):
            cols=slice(4*n,4*n+4)
            rows['相位'].append(dict(clip=label,group=name,ms=half*.5,age_mean_ms=np.mean(t0-t[idx])/MS,
                age_max_ms=max(t0-t[idx])/MS,slots=digest(t[idx]),targets=digest(u[idx,cols]),
                reading_rms=rms(obs[:,cols]),pd_rms=rms(pd[:,cols]),raw_err=rms(pd[:,cols]-obs[:,cols]),
                scaled_err=rms(pd[:,cols]*RATIO[cols]-obs[:,cols])))
    hist=output_history(x,j)
    return j,k,obs,predictions[0],predictions[10],hist

def clocks(rows,x,b,s,seed,sig,grid,ids):
    label=s['clip']
    old,=[r for r in read(OLD/'闭环/切入.csv') if r['clip']==label]
    require(int(old['first'])==b and int(old['cut'])==grid[0] and old['seed']==sig,'seed')
    out=dict(clip=label,direction=s['direction'],b_ns=b,cut_ns=grid[0],publication_ns=s['start'],
             publication_delta_ms=(s['start']-b)/MS,initial_imu=old['imu'],initial_state=old['joint'],seed=sig)
    for name,t,h,maxgap in [('mit',x.tx,x.r['raw_target_mono_ns'],4),
            ('joint',x.jt,x.r['mono_ns'],4),('imu',x.it,x.r['raw_imu_mono_ns'],10)]:
        idx=slice(t.searchsorted(grid[0])-1,t.searchsorted(b+480*MS)+1)
        delta=np.diff(t[idx])/MS
        require(0<delta.min()<=delta.max()<=maxgap,'transport')
        out[name+'_max_ms']=delta.max()
        out[name+'_host_max_ms']=np.diff(h[idx]).max()/MS
        if name=='mit':
            count=np.diff(x.r['raw_target'][idx,:,6],axis=0)%200
            out['sequence_errors']=int(np.count_nonzero(count!=1))
            require(not out['sequence_errors'],'MIT sequence')
    rows['原点'].append(out)

def readout(rows,label,b,x,g,tape,z,j,k,obs,p0,p5,history):
    # Measurement-side age/state decomposition is evaluated only after the raw run.
    matching=drive(tape[k],x.j[j,:,0],x.j[j,:,1])
    torque=z.tau[k]
    e=torque*RATIO-obs
    components=np.stack([(torque-matching)*RATIO,(matching-p5)*RATIO,p5*RATIO-obs],axis=-1)
    np.testing.assert_allclose(components.sum(-1),e,atol=1.e-12,rtol=0)
    for a,axis in enumerate(ref.AXES):
        for ii,p in enumerate(j):
            m=k[ii]
            rows['采样'].append(dict(clip=label,axis=axis,joint_ns=x.jt[p],grid_ns=g[m],offset_ms=(x.jt[p]-b)/MS,
                q=x.j[p,a,0],dq=x.j[p,a,1],reading=obs[ii,a],pd0=p0[ii,a],pd5=p5[ii,a],history=history[ii,a],
                pd_same=matching[ii,a],q_sim=z.h[m,10+a],dq_sim=z.h[m,26+a],act_sim=torque[ii,a],
                contact_sim=z.f[m,a,1],normal_N=z.load[m,a%4]))
    for ms in TIMES:
        take=x.jt[j]<b+ms*MS
        for n,name in enumerate(GROUPS):
            cols=slice(4*n,4*n+4)
            part=components[take,cols].reshape(-1,3)
            frac=portion(part,e[take,cols].reshape(-1))
            rows['力矩通道'].append(dict(clip=label,ms=ms,group=name,n=int(take.sum()),raw_err=rms(torque[take,cols]-obs[take,cols]),
                scaled_err=rms(e[take,cols]),**{key+'_rms':rms(v) for key,v in zip(PRES,part.T)},
                **{key+'_share':v for key,v in zip(PRES,frac)}))
        for a,axis in enumerate(ref.AXES):
            r=obs[take,a]
            d=dict(clip=label,ms=ms,axis=axis,n=len(r),ratio=RATIO[a],reading_rms=rms(r),reading_abs=max(abs(r)))
            for key,target in [('pd0',p0),('pd5',p5),('same',matching),('act',torque),('history',history)]:
                v=target[take,a]
                d[key]=rms(v)
                d[key+'_err']=rms(v-r)
                d[key+'_scaled_err']=rms((RATIO[a] if key!='history' else 1.)*v-r)
            rows['基线力矩'].append(d)
        use=(g>=b)&(g<b+ms*MS)
        for n,name in enumerate(GROUPS):
            cols=slice(n*4,n*4+4)
            tm=z.f[use,cols].reshape(-1,4)
            dv=z.dv[use,cols].reshape(-1,4)
            share=portion(dv,dv.sum(-1))
            d=dict(clip=label,group=name,ms=ms,n=int(use.sum()),dv=rms(dv.sum(-1)))
            for a,key in enumerate(PARTS):
                d.update({key+'_Nm':rms(tm[:,a]),key+'_dv':rms(dv[:,a]),key+'_share':share[a]})
            rows['力学'].append(d)

def score(rows,label,b,x,g,cmd,z,mode,j,k,obs,p5):
    begin=digest(z.h[0])
    trace=digest(z.h,z.tau)
    commands=digest(cmd)
    if mode=='raw':
        old=[r for r in read(OLD/'闭环/轨迹.csv') if r['clip']==label and r['origin']=='causal' and r['arm']=='raw']
        require(len(old)==4 and all(r['initial']==begin and r['trace']==trace and r['commands']==commands for r in old),'baseline')
    rows['迹线'].append(dict(clip=label,arm=mode,initial=begin,trace=trace,commands=commands,forces=digest(z.load),
        velocity_closure=z.err if mode=='raw' else '',actuator_closure=z.aerr,normal_closure=z.nerr,capped=z.capped,
        uses_measured_leg_input=int(mode in ('read20','pd20'))))
    with patch.object(ref,'PERIODS',TIMES):
        scores=ref.compare(dict(b_ns=b),x.jt,x.j,x.it,x.imu,g,z.h)
    for d in scores:
        ms=d['ms']
        if mode=='raw' and ms>=40:
            known,=[r for r in old if int(r['ms'])==ms]
            require(all(float(known[key])==d[key] for key in ('hip','leg8','wheel','gyro','tilt','worst')),'raw score')
        take=x.jt[j]<b+ms*MS
        t,jj=k[take],j[take]
        window=(g>=b)&(g<b+ms*MS)
        ve=z.h[t,26:]-x.j[jj,:,1]
        u=z.tau[t]
        base=dict(clip=label,arm=mode,ms=ms)
        v={name+'_v':rms(ve[:,i*4:i*4+4]) for i,name in enumerate(GROUPS[:3])}
        rows['轨迹'].append(dict(**base,j_n=d['j_n'],i_n=d['i_n'],**v,leg_v=rms(ve[:,:12]),
            **{k:d[k] for k in ('wheel','hip','leg8','gyro','tilt','worst')},
            act_r=rms(u[:,:12]-obs[take,:12]),act_pd=rms(u[:,:12]-p5[take,:12]),
            peakN=float(np.max(z.load[window])),any_air_fraction=np.mean((z.load[window]<10.).any(axis=1))))
        for a,axis in enumerate(ref.AXES):
            rows['分轴'].append(dict(**base,axis=axis,v_rmse=rms(ve[:,a]),v_bias=np.mean(ve[:,a]),
                v_real=rms(x.j[jj,a,1]),v_sim=rms(z.h[t,26+a]),act=rms(u[:,a]),
                read_err=rms(u[:,a]-obs[take,a]),pd5_err=rms(u[:,a]-p5[take,a])))
        for i,leg in enumerate(DIRECTIONS):
            load=z.load[window,i]
            on=np.flatnonzero(load>=10.)
            rows['接地'].append(dict(**base,leg=leg,initial_gap_mm=z.gaps[i]*1000,first_loaded_ms=.5*on[0] if len(on) else '',
                peak_N=load.max(),rms_N=rms(load),impulse_Ns=.0005*load.sum(),loaded_fraction=len(on)/len(load)))

def trial(i):
    x=INPUT
    s=x.sg[i]
    label=s['clip']
    k=np.flatnonzero(x.mode&~np.r_[True,x.mode[:-1]])[i]
    require(label==CLIPS[i] and x.pub[k]==s['start'] and x.mode[k:k+48].all(),'case')
    b=int(x.st[k])
    cut=b-3*STEP
    grid=np.arange(cut,b+480*MS,STEP,dtype=np.int64)
    seed,sig=construct(x,cut)
    ids=ref.rec.sim.verify_model(x.world.model,ref.AXES)
    rows={key:[] for key in KEYS}
    clocks(rows,x,b,s,seed,sig,grid,ids)
    block=(x.tx>=cut-50*MS)&(x.tx<=grid[-1]+10*MS)
    tx,u=x.tx[block],x.u[block]
    raw=arm_tape('record',cut,grid,tx,u,None,None)
    j,k,obs,p0,p5,history=field(rows,label,x,b,grid,tx,u)
    # Diagnostic substitutions only use actual board packets available by the step.
    pre=grid[grid<b+20*MS]
    recent=np.flatnonzero((x.jt>cut-15*MS)&(x.jt<pre[-1]+5*MS))
    ix=select(x.jt[recent],pre,0)
    idx=recent[ix]
    observed=(x.r['tau'][idx][:,x.perm],drive(u[select(tx,x.jt[recent],5*MS)[ix]],x.j[idx,:,0],x.j[idx,:,1]))
    for arm in ARMS:
        tape=request(arm,grid,tx,u,raw)
        z=integrate(arm,x.world,seed,ids,tape,grid-b,observed if arm in ('read20','pd20') else None)
        score(rows,label,b,x,grid,tape,z,arm,j,k,obs,p5)
        if arm=='raw':readout(rows,label,b,x,grid,tape,z,j,k,obs,p0,p5,history)
    return rows

def aggregate(data):
    result=[]
    for mode in ARMS:
        for ms in TIMES:
            def select_rows(key):return [r for r in data if r['arm']==key and r['ms']==ms]
            block=select_rows(mode)
            raw=select_rows('raw')
            require(tuple(r['clip'] for r in block)==CLIPS==tuple(r['clip'] for r in raw),'population')
            row=dict(arm=mode,ms=ms)
            for k in METRICS:
                v=np.array([r[k] for r in block])
                init=np.array([r[k] for r in raw])
                row[k]=rms(v)
                row[k+'_wins']=int((v<init).sum())
            result.append(row)
    return result

def run(dest,n):
    global INPUT
    require(1<=n<=4 and dest.parent.resolve()==HERE and not dest.exists(),'output or workers')
    require(sha(OLD.parent/'SHA256SUMS')==PIN and sha(LOCK)==OUTPUT,'history')
    for line in (OLD.parent/'SHA256SUMS').read_text().splitlines():
        key,a=line.split('  ',1)
        require(sha(ROOT/a)==key,a)
    INPUT=prepare()
    with ProcessPoolExecutor(n,mp_context=get_context('fork')) as jobs:
        results=list(jobs.map(trial,range(4)))
    merged={k:[r for case in results for r in case[k]] for k in KEYS}
    merged['汇总']=aggregate(merged['轨迹'])
    dest.mkdir()
    for name,rows in merged.items():
        dump(dest/(name+'.csv'),rows)
        print(name,len(rows))
    modules={Path(m.__file__) for k,m in sys.modules.items() if k.startswith('s2r_') and getattr(m,'__file__',None)}
    files={*modules,*Path(__file__).parent.glob('effort_*.py'),HERE/'plan.md',HERE/'supplement.md',LOCK}
    meta=dict(device=src.DEVICE,urdf=src.SHA,mujoco=mj.__version__,numpy=np.__version__,python=sys.version.split()[0],
        arms=ARMS,axes=ref.AXES,periods_ms=TIMES,previous=PIN,locked_C=OUTPUT,files={str(f.relative_to(ROOT)):sha(f) for f in files},
        captures={str(k.relative_to(src.BASE)):v for k,v in PINS.items()},profile='historical_B_only')
    (dest/'来源.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
