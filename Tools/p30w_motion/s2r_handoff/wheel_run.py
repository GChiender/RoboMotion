"""Causal wheel feedback only; raw onboard packets never enter predict()."""
from pathlib import Path
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from s2r_async import wheel_run as prior
from s2r_async.wheel_run import s,read,write,load,sha,csv_out,TRAIN,TEST,require,ROOT,mj,H
from .wheel import curve_entries,TAPS,MODELS,KINDS,MS,STEP,WIDTHS,OFFSETS,valid,observe,curve,choose,forecast_age

WORK=ROOT/'unit_tests/task_p30w_s2r_handoff/wheel'
s.au.WORK=s.e.SCRATCH=s.policy_clock.WORK=WORK

def predict(reset,req,board,obs,clock,i,kind,mode,lag):
    r,slots,prev=prior.initialize(reset,req,board,obs,clock,i,kind)
    w,d=r.world,r.data
    states=[s.e.record(r)]
    commands=[]
    old,new=obs['prior'][-1],obs['mit']
    pub={t:k for k,t in enumerate(slots)}
    sensor=set(slots-4)
    imu=set(slots-10)
    v=np.empty((401,4))
    for j in range(401):
        v[j]=d.qvel[w.vi[-4:]]
        if j in sensor:
            r.pos,r.vel=d.qpos[w.qi],d.qvel[w.vi]
            r.vel[-4:]=observe(v,j,mode,lag)
        if j in imu:r.omega,r.down=d.qvel[3:6].copy(),w.gravity()
        if j in pub:
            k=pub[j]+2*i
            old=new
            if r.fire[k]:
                new=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[k]])
            w.previous=new
            r.targets.append(new)
            commands.append(new[12:,1].copy())
            prev=j
        if j==400:break
        r._advance(s.e.held(r.delay,new,old,j-prev),1)
        if j%40==39:states.append(s.e.record(r))
    require(len(commands)==20 and not any(g.number for g in d.warning),'unstable')
    return np.stack(states),np.stack(commands),v,slots

def closed(raw,at,onset,order,i,resets,lag):
    pre=s.state.cut(raw,at)
    obs=s.state.estimate(pre,at,onset,order)
    clock=s.timing.anchor(obs['times'],at)
    c=raw['cmd_board_ns']
    k=c.searchsorted(at)
    req=s.hold(c[:k],raw['cmd'][:k],at,200*MS)
    board=at+np.arange(-i,11)*20*MS
    require(max(*obs['last'],c[k-1])<at,'prefix')
    age=forecast_age(pre['state_board_ns'],at)
    all_modes=[]
    for kind,r in zip(KINDS,resets,strict=True):
        modes=[predict(r,req,board,obs,clock,i,kind,m,lag)for m in TAPS]
        all_modes.append([np.stack(x) for x in zip(*modes)])
    sim,cmd,v,slots=(np.stack(x)for x in zip(*all_modes))
    np.testing.assert_array_equal(v[:,:,[0,*H]],sim[:,:,:,38:42])
    require((slots==slots[0,0]).all(),'timing')
    return dict(start=at,age_hat=age,sim=sim,velocity=v,commands=cmd,slots=slots[0,0],
        cutoff=np.r_[obs['last'],c[k-1]])

def series(inputs,n,side):
    raw,b=s.state.source(inputs,n)
    ix=list(s.windows(b['board'],*b['edges'][side]))
    start=b['board'][ix[0]]
    end=b['board'][ix[-1]+10]
    require(end-start==len(ix)*200*MS,'coverage')
    return raw,b,ix,start,end

def calibrate(inputs,n,side):
    raw,b,ix,start,end=series(inputs,n,side)
    tag=s.a.signed(n,side)
    stamp=raw['state_board_ns']
    span=slice(*stamp.searchsorted([start,end]))
    t=stamp[span]-start
    x=raw['state'][span,3::4]
    require(np.max(np.diff(t))<4*MS and np.all(x[:,:,5]==4096) and not np.any(x[:,:,6]),'support')
    q,v=x[:,:,0],x[:,:,1]
    rows=[];curves=[];train=[]
    for calendar,clock in [('board',t*1.e-9),('period',.002*np.arange(len(t)))]:
        for length in WIDTHS:
            mask,loss=curve(clock,q,v,length)
            for j,axis in enumerate(raw['joint_names'][3::4]):
                z=mask[:,j]
                y=loss[:,j]
                count=int(z.sum())
                head=dict(source=n,segment=tag,axis=axis,clock=calendar,width=length*2,packets=len(t),
                        sat=int(np.sum(abs(q[:,j])>=12.49)),valid=count,unsupported=len(z)-count)
                k=int(y.argmin()) if count else None
                rows.append(dict(**head,best_ms=OFFSETS[k] if count>=100 else None,
                       raw=y[24] if count else None,best=y[k] if count>=100 else None))
                if calendar=='board' and n=='D1':train.append((length,j,count,y))
                curves.extend(curve_entries(head,count,y))
    return rows,curves,train

def trial(job):
    inputs,old,dest,n,side,lag=job
    tag=s.a.signed(n,side)
    raw,b,ix,start,end=series(inputs,n,side)
    index=next(r for r in read(old/'轨迹.csv') if r['segment']==tag)
    file=old/index['file']
    require(sha(file)==index['sha256'],'old trace')
    with np.load(file)as f:ref=dict(f)
    order=b['order'].argsort()
    resets=[s.Reset()for _ in KINDS]
    out=[]
    for j,i in enumerate(ix):
        at=int(b['board'][i])
        x=closed(raw,at,int(b['edges'][0,0]),order,i,resets,lag)
        np.testing.assert_array_equal(x['sim'][:,0],ref['sim'][j,[0,16,18]])
        np.testing.assert_array_equal(x['slots'],ref['ticks'][j])
        np.testing.assert_array_equal(x['cutoff'],ref['last'][j])
        np.testing.assert_array_equal(x['commands'][0,0],ref['mit'][j,:,12:,1])
        np.testing.assert_array_equal(x['commands'][1:,0],ref['other_mit'][j,[0,2],:,12:,1])
        # Evaluation references become available here only.
        stamp=raw['state_board_ns']
        a,d=stamp.searchsorted([at,at+20*MS],'right')-1
        q=raw['state'][a:d+1,order[-4:],0]
        keep=valid(q,d-a)[0]
        rate=(q[-1]-q[0])/((stamp[d]-stamp[a])*1e-9)
        x.update(encoder_rate=rate,encoder_valid=keep,encoder_dates=stamp[[a,d]],
            age=ref['age'][j],truth=ref['actual'][j,:,:,:2],gyro=ref['gyro'][j],target=ref['target'][j,:,12:,1])
        out.append(x)
    f=dest/(tag+'.npz')
    with f.open('xb')as fp:np.savez_compressed(fp,**{k:np.stack([r[k]for r in out])for k in out[0]},
        axes=b['axis_names'],models=MODELS,taps=TAPS,lag_ticks=lag)
    print(tag,len(out),f.stat().st_size,flush=True)
    return dict(source=n,segment=tag,n=len(out),file=f.name,sha256=sha(f),ref=index['sha256'],
                raw=index['raw'],cmd=index['cmd'])

def run(inputs,old,out,stage):
    train=stage=='train'
    require(stage in ('train','review'),'stage')
    code=[Path(__file__),Path(__file__).with_name('wheel.py'),Path(prior.__file__),WORK/'plan.md']
    settings=dict(train=list(TRAIN),review=list(TEST),taps=list(TAPS),models=list(MODELS),
        source=sha(old/'冻结.json'),mujoco=mj.__version__,numpy=np.__version__,
        code={str(p.relative_to(ROOT)):sha(p)for p in code})
    if train:
        out.mkdir()
        write(out/'设计.json',settings)
    else:
        lock=load(out/'冻结.json')
        require(settings==load(out/'设计.json') and lock['design']==sha(out/'设计.json') and
            lock['development']==sha(out/'开发/轨迹.csv') and lock['curve']==sha(out/'开发/曲线.csv'),'lock')
    stage='开发' if train else '复验'
    dest=out/stage
    dest.mkdir()
    cases=[(n,side) for n in (TRAIN if train else TEST) for side in range(1+int(n.startswith('D')))]
    rows=[];curves=[];data=[]
    for n,side in cases:
        r,c,m=calibrate(inputs,n,side)
        rows.extend(r);curves.extend(c);data.extend(m)
    csv_out(dest/'曲线.csv',curves)
    if train:
        best,lag,costs=choose('D1',data)
        write(out/'选择.json',dict(best=best,lag=lag,ms=list(OFFSETS),rmse=list(costs)))
    else:lag=lock['lag']
    mapping={(r['segment'],r['axis'],r['clock'],r['width']):r['rmse'] for r in curves if r['lag_ms']==.5*lag}
    for r in rows:r['chosen']=mapping.get((r['segment'],r['axis'],r['clock'],r['width']))
    csv_out(dest/'位置.csv',rows)
    print('lag ticks',lag,flush=True)
    jobs=[(inputs,old/stage,dest,n,side,lag) for n,side in cases]
    with ProcessPoolExecutor(max_workers=3)as pool:index=list(pool.map(trial,jobs))
    require(sum(r['n']for r in index)==(169 if train else 161),'scope')
    csv_out(dest/'轨迹.csv',index)
    if train:write(out/'冻结.json',dict(design=sha(out/'设计.json'),development=sha(dest/'轨迹.csv'),
         curve=sha(dest/'曲线.csv'),choice=sha(out/'选择.json'),lag=lag))
if __name__=='__main__':
    *args,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,args)),Path(old),Path(out),stage)
