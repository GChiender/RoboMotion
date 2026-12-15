"""Matched 0.5 ms physical rollouts from frozen C8 transforms on later turns."""
import sys,os,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from tempfile import TemporaryDirectory
from functools import partial
import mujoco as mj
import numpy as np
from s2r_hipphase import plant_run as ref
from s2r_hipphase.plant_math import MS,STEP,arm_tape,sample
from s2r_wheelphase import fusion
from s2r_wheelphase.roll import material,replay,digest
from s2r_contactbias.phase_math import offsets,energy
from .turn_source import (HERE,Path,ROOT,PREV,FILES,need,sha,src,AXES,P72,G72,read,
                          frozen,capture,prior)
from .turn_math import (OFFSETS,ARMS,available,support,angle,yaw,convert,recover,
                        increment,G)
EXTRA=('half','mix','smooth')
PERIODS=(40,120,240,480)

def world():
    _,raw,a,_=ref.rec.sim.archive('CL2')
    _,state,_=ref.plant.predict('CL2',raw,dict(a,t=a['t'][:2]),{0})
    w=state['world']
    m=w.model
    ids=ref.rec.sim.verify_model(m,AXES)
    need(m.opt.timestep==.0005 and m.opt.integrator==mj.mjtIntegrator.mjINT_EULER,'model')
    np.testing.assert_array_equal(m.opt.gravity,G)
    return w,ids

def seed(w,ids,config,it,imu,jt,j):
    B,W,f=config
    obs=f.sensor(imu)
    np.testing.assert_allclose(obs,convert(imu,B,W),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(f.delta(it,obs),increment(it,obs,f.g),atol=1.e-12,rtol=0)
    # FK and inertial velocity use only the observations up to the start of the forecast.
    w.model.opt.gravity[:]=f.g
    with patch.object(fusion,'increment',f.delta):
        v,h,history=material(w,ids,it,obs,jt,j)
    d,gap=ref.dr.s.initialize(w,ids,obs[-1],*j[-1].T,1)
    d.qvel[:3]=v['gap120']
    mj.mj_forward(w.model,d)
    d.qacc_warmstart[:]=0.
    need(abs(gap-np.ptp(h)*1000)<1.e-9,'seed height')
    return d,history,gap

def old_check(w,ids,models):
    # Cross-check an original 72nd-layer static-to-moving boundary before loading later turns.
    jobs,files=ref.rec.records()
    k,on,off,r,a,perm,*_=ref.rec.extract(*next(job for job in jobs if job[0]['clip']=='右横移_001'))
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt,j=r['send_ns'],r['state'][:,perm,:2]
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    i=offsets(it,on,off,0)[0]
    b=it[i]
    grid=b+np.arange(960)*STEP
    raw=arm_tape('record',b,grid,tx,u,None,None)
    rows=read(PREV/'main/缩放/摘要.csv')
    prefix=slice(jt.searchsorted(it[i-24],'right')-1,jt.searchsorted(b,'right'))
    checks=[]
    for arm in ('gap120','half'):
        locked,=[x for x in rows if x['arm']==arm and x['clip']==k and int(x['seed_ns'])==b]
        d,h,_=seed(w,ids,models[arm],it[i-24:i+1],imu[i-24:i+1],jt[prefix],j[prefix])
        trace=digest(*replay(w,d,raw))
        need(h==locked['history'] and digest(grid,raw)==locked['command'] and trace==locked['trace'],'72 trajectory')
        checks.append(dict(arm=arm,clip=k,b_ns=int(b),history=h,trajectory=trace))
    return checks,files

def compare(key,stream,grid,x,velocity,ends):
    jt,j,it,imu,_,_=stream
    b=key['seed_ns']
    with patch.object(ref,'PERIODS',ends):
        scores=ref.compare(dict(**key,b_ns=b,skip=0),jt,j,it,imu,grid,x)
    start=it.searchsorted(b)
    for row in scores:
        end=b+row['ms']*MS
        ii,ik=sample(it,b,end,grid)
        ji,jk=sample(jt,b,end,grid)
        yy=angle(yaw(x[ik][:,[4,5,6,3]]),yaw(imu[ii,6:]))
        e=energy(x[jk,10:14]-j[ji,:4,0])
        need(abs(e.pop('hip')-row['hip'])<1.e-12,'modes')
        hist=slice(start,ii[-1]+1)
        dv=increment(it[hist],imu[hist],G)[0]
        # Euler advances translation by the velocity at the next physics step.
        final=(x[ik[-1],:3]-x[ik[-1]-1,:3])/.0005
        dy=final-velocity-dv
        row.update(**e,yaw=ref.rms(yy),yaw_end=float(yy[-1]),
                   dv_xy=float(np.linalg.norm(dy[:2])),dv_z=abs(dy[2]),
                   imu_match_us=(it[ii]-grid[ik]).max()/1000,
                   joint_match_us=(jt[ji]-grid[jk]).max()/1000)
    return scores

def roll(w,ids,models,stream,reason,key,on,i,shift,span):
    jt,j,it,imu,tx,u=stream
    b=int(it[i])
    end=b+span*MS
    support(it,it[i-24],end,10)
    support(jt,it[i-24],end,4)
    support(tx,it[i-24]-8*MS,end,4)
    grid=b+np.arange(span*2)*STEP
    raw,lag=(arm_tape(a,b,grid,tx,u,None,None) for a in ('record','wheel55'))
    np.testing.assert_array_equal(lag[:,:12],raw[:,:12])
    np.testing.assert_array_equal(lag[11:,12:],raw[:-11,12:])
    p=jt.searchsorted(b,'right')-1
    prefix=slice(jt.searchsorted(it[i-24],'right')-1,p+1)
    hist=slice(i-24,i+1)
    cmd=digest(grid,raw)
    out=[];audit=[]
    for name,config in models.items():
        B,W,f=config
        d,h,gap=seed(w,ids,config,it[hist],imu[hist],jt[prefix],j[prefix])
        for extra in ([False,True] if name in EXTRA else [False]):
            arm=name+('55' if extra else '')
            tape=lag if extra else raw
            x,tau=replay(w,d,tape)
            sig=digest(x,tau)
            y=f.restore(x)
            np.testing.assert_allclose(y[::113],recover(x[::113],B,W),rtol=0,atol=1.e-12)
            np.testing.assert_allclose(y[0,3:7],imu[i,[9,6,7,8]]/np.linalg.norm(imu[i,6:]),atol=1.e-12,rtol=0)
            np.testing.assert_allclose(y[0,7:10],imu[i,3:6],atol=1.e-12,rtol=0)
            np.testing.assert_array_equal(y[0,10:26],j[p,:,0])
            np.testing.assert_array_equal(y[0,26:],j[p,:,1])
            label=dict(shift=shift,session='C',clip=key,ms0=(b-on)/MS,seed_ns=b,arm=arm,
                       status='aborted',reason=reason)
            v=W.T@d.qvel[:3]
            audit.append(dict(**label,span_ms=span,history=h,source_first=int(it[i-24]),
                        joint_last=int(jt[p]),command=cmd,tape=digest(grid,tape),
                        trace=sig,observed=digest(y),gap_mm=gap,vx=v[0],vy=v[1],vz=v[2],
                        gx=f.g[0],gy=f.g[1],gz=f.g[2]))
            out.extend(compare(label,stream,grid,y,v,PERIODS if span==480 else (span,)))
    return out,audit

def piece(task):
    key,shift=task
    stream,info,*_=captures[key]
    w,ids=physics
    it=stream[2]
    on,off=info['start_ns'],info['stop_ns']
    reason=info['reason']
    if shift in OFFSETS:
        indices,_=available(it,on+shift*MS,off)
        need(indices==offsets(it,on,off,shift),'offsets')
        cases=[(i,480) for i in indices]
    elif shift==-1:
        cases=[(int(it.searchsorted(off-120*MS)),480)]
    else:
        need(shift==-2,'unknown offset')
        i=int(it.searchsorted(on))
        cases=[(i,int((off+480*MS-it[i]+MS-1)//MS))]
    rows=[];logs=[]
    for i,ms in cases:
        out,traces=roll(w,ids,models,stream,reason,key,on,i,shift,ms)
        rows.extend(out);logs.extend(traces)
    print(key,shift,len(cases),len(rows),flush=True)
    return shift,rows,logs

def main(dest,n):
    global models,captures,physics
    need(0<n<=5 and not dest.exists() and dest.parent==HERE and Path(os.environ['TMPDIR'])==HERE,'output')
    parent=frozen()
    models,train=prior()
    physics=world()
    checks,files=old_check(*physics,models)
    latest=max(train['cuts'].values())
    captures={k:capture(k,latest) for k in FILES}
    for *_,sources in captures.values():files.update(sources)
    jobs=[(k,s) for s in (0,-1,-2,150,300,450) for k in FILES]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        runs=list(pool.map(piece,jobs))
    with TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'data'
        p.mkdir()
        for label,shift in [('逐窗',OFFSETS),('制动',[-1]),('整段',[-2])]:
            ref.dump(p/(label+'.csv'),[row for s,rows,logs in runs if s in shift for row in rows])
        ref.dump(p/'轨迹.csv',[r for s,rows,logs in runs for r in logs])
        ref.dump(p/'原始标签.csv',[c[1] for c in captures.values()])
        ref.dump(p/'时序.csv',[r for c in captures.values() for r in c[2]])
        ref.dump(p/'覆盖.csv',[r for c in captures.values() for r in c[3]])
        code=Path(__file__).parent
        ref.put(p/'来源.json',dict(device=src.DEVICE,urdf=src.SHA,geometry=G72,parent=P72,
           inputs=parent,files=files,calibration=train,original=checks,
           axes=AXES,numpy=np.__version__,mujoco=mj.__version__,
           code={q.name:sha(q) for q in (code/'turn_math.py',code/'turn_source.py',
                 code/'turn_run.py',code/'frame.py',HERE/'plan.md')}))
        p.rename(dest)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
