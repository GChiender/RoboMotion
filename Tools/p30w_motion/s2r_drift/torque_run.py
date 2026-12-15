"""Offline actuator equivalence test. No reference data available to closed()."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from s2r_handoff.wheel_run import prior,s,read,write,load,sha,csv_out,require,ROOT,mj,H,MS,STEP,series
from s2r_contact import body
from .torque import I,GRID,TRAIN,TEST,NAMES,SCALES,physical,readout,choose
WORK=ROOT/'unit_tests/task_p30w_s2r_drift/torque'
s.au.WORK=s.e.SCRATCH=s.policy_clock.WORK=WORK
RMS=lambda x:float(np.mean(x*x)**.5)

def packets(inputs,n,side):
    raw,b,ix,start,end=series(inputs,n,side)
    st=raw['state_board_ns']
    lo,hi=st.searchsorted([start,end])
    t=st[lo-1:hi]
    x=raw['state'][lo-1:hi,3::4]
    u=raw['target_board_ns']
    y=raw['target'][:,3::4]
    require((np.diff(t)>0).all() and np.diff(t).max()<4*MS and (x[:,:,5]==4096).all() and not x[:,:,6].any(),'health')
    def lag(dt):
        p=t-int(dt*MS)
        ids=u.searchsorted(p,'right')-1
        require(ids[0]>=0 and np.max(p-u[ids])<=4*MS,'target age')
        a=y[ids]
        require(np.all(a[:,:,[0,2,3,4,5]]==[0.,0.,0.,3.,60.]),'gain')
        return a[:,:,1]
    v=x[:,:,1]
    u0=lag(5.5)
    return dict(stamp=t,u=u0,v=v,tau=x[1:,:,2],early=lag(3.5),late=lag(7.5),names=raw['joint_names'][3::4])

def regress(inputs,dest,cases,frozen):
    rows=[];targets=defaultdict(list)
    data={}
    for n,j in cases:
        d=packets(inputs,n,j)
        tag=s.a.signed(n,j)
        data[tag]=d
        v,u,tau=[d[k]for k in ('v','u','tau')]
        e=np.stack([readout(u,v,*p)-tau for p in GRID])
        targets[n].append(e)
        for i,(f,b)in enumerate(GRID):
            rows.append(dict(segment=tag,fraction=f,beta=b,samples=tau.size,rmse=RMS(e[i])))
    if frozen is None:
        require(tuple(targets)==TRAIN,'development')
        loss=np.stack([np.mean(np.concatenate(z,axis=1)**2,axis=(1,2))for z in targets.values()])
        f,b=GRID[np.argmin(np.mean(loss/loss[:,:1],axis=0))]
    else:f,b=frozen
    checks=[]
    for tag,d in data.items():
        u,v,tau=[d[k]for k in ('u','v','tau')]
        p=3*(u[1:]-v[1:])
        edge=np.diff(u,axis=0)!=0
        eq=readout(u,v,f,b)
        for j,key in enumerate([*d['names'],'all']):
            keep=np.ones_like(tau,dtype=bool)if j==4 else np.broadcast_to(np.arange(4)==j,tau.shape)
            for group,a in [('all',keep),('change',keep&edge),('hold',keep&~edge)]:
                def rm(x):return RMS((x-tau)[a])
                checks.append(dict(segment=tag,axis=key,group=group,count=int(a.sum()),
                    peak_tau=abs(tau[a]).max(),peak_pd=abs(p[a]).max(),over_limit=int(sum(abs(p[a])>=60)),
                    slope=(p[a]@tau[a])/(p[a]@p[a]),half=rm(.5*p),edge=rm(readout(u,v,f,0)),
                    model=rm(eq),wrong=rm(readout(np.roll(u,1,axis=1),v,f,b)),
                    early=rm(readout(d['early'],v,f,b)),late=rm(readout(d['late'],v,f,b))))
    csv_out(dest/'回读搜索.csv',rows)
    csv_out(dest/'同轴.csv',checks)
    print('readout f,b',f,b,flush=True)
    return [f,b]

def config(tag,f):
    if tag in NAMES[:6]:p=physical(SCALES[NAMES.index(tag)])
    elif tag=='gain050':p=(.5,.015,.05,.45)
    else:p=physical(1.)
    return (*p,10 if tag=='lag5' else 12 if tag=='lag6' else 11,f if tag=='ramp' else 0.)

def initialize(reset,req,board,obs,clock,i,par):
    gain,arm,dryv,loss,delay,frac=par
    delta,first=clock
    if reset.last is None:
        r,_=s.e.create(req,board,1450,delta)
        reset.last=r
        m=r.world.model
        prior.transfer.set_spin(m,(1.,arm,dryv,loss,delay/2))
        r.delay[-4:]=delay
        r.wheel_ids={}
        for j,axis in enumerate(r.actor.driver.walk.names[-4:]):
            a=m.actuator('motor_'+axis)
            a.gainprm[0]=gain
            ident=m.geom(axis[:2]+'_foot_0').id
            r.wheel_ids[ident]=j
            require(abs(m.body(axis[:2]+'_foot').inertia[0]-I)<1e-9,'inertia')
    r,_=reset.create(req,board,1450,delta)
    n=2*i
    r.fire[n-10:]=s.timing.cycle(r.walking[n-10:],first)
    require(r.walking[n-11:].all(),'walking')
    s.state.install(r,i,dict(obs,t=obs['t']+delta),'z',True,-.003)
    slots=(r.ticks[n:-2]-board[i]+STEP//2)//STEP
    prev=int(slots[0])-40+(0 if first else 20)
    return r,slots,prev

def predict(reset,req,board,obs,clock,i,par):
    r,slots,prev=initialize(reset,req,board,obs,clock,i,par)
    delay,frac=par[-2:]
    w,d=r.world,r.data
    states=[s.e.record(r)]
    targets=[]
    old,new=obs['prior'][-1],obs['mit']
    pub={t:k for k,t in enumerate(slots)}
    sensor=set(slots-4);imu=set(slots-10)
    effort=[];force=np.zeros(6);normal=np.zeros(4)
    for j in range(401):
        if j in sensor:r.pos,r.vel=d.qpos[w.qi],d.qvel[w.vi]
        if j in imu:r.omega,r.down=d.qvel[3:6].copy(),w.gravity()
        if j in pub:
            k=pub[j]+2*i
            old=new
            if r.fire[k]:new=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[k]])
            w.previous=new
            r.targets.append(new)
            targets.append(new)
            prev=j
        if j==400:break
        cmd=s.e.held(r.delay,new,old,j-prev)
        if frac and delay<=j-prev<delay+4:cmd[-4:,1]+=frac*(old[-4:,1]-new[-4:,1])
        r._advance(cmd,1)
        if j<40:
            effort.append(d.qfrc_actuator[w.vi[-4:]].copy())
            for k in range(d.ncon):
                a,b=d.contact[k].geom
                idx=r.wheel_ids.get(b if a==0 else a if b==0 else -1)
                if idx is None:continue
                mj.mj_contactForce(w.model,d,k,force)
                normal[idx]+=force[0]/40
        if j%40==39:states.append(s.e.record(r))
    require(len(targets)==20 and not any(g.number for g in d.warning),'solver')
    return np.stack(states),np.stack(targets),normal,np.stack(effort)

def closed(raw,at,onset,order,i,resets,plans):
    pre=s.state.cut(raw,at)
    obs=s.state.estimate(pre,at,onset,order)
    clock=s.timing.anchor(obs['times'],at)
    c=raw['cmd_board_ns']
    k=c.searchsorted(at)
    req=s.hold(c[:k],raw['cmd'][:k],at,200*MS)
    board=at+np.arange(-i,11)*20*MS
    require(max(*obs['last'],c[k-1])<at,'prefix')
    sims=[predict(x,req,board,obs,clock,i,p) for x,p in zip(resets,plans,strict=True)]
    sim,mit,normal,tau=[np.stack(z) for z in zip(*sims)]
    return obs,clock,dict(start=at,sim=sim,mit=mit,normal=normal,torque=tau,cutoff=np.r_[obs['last'],c[k-1]])

def trial(job):
    inputs,old,dest,n,side,plans=job
    raw,b,ix,start,end=series(inputs,n,side)
    tag=s.a.signed(n,side)
    item=next(r for r in read(old/'轨迹.csv')if r['segment']==tag)
    require(sha(old/item['file'])==item['sha256'],'reference')
    with np.load(old/item['file'])as f:ref=dict(f)
    order=b['order'].argsort()
    resets=[s.Reset()for _ in plans]
    proxy=body.load(inputs[0],tag)
    rows=[]
    for j,i in enumerate(ix):
        at=int(b['board'][i])
        obs,clock,z=closed(raw,at,int(b['edges'][0,0]),order,i,resets,plans)
        np.testing.assert_array_equal(z['sim'][0],ref['sim'][j,18])
        np.testing.assert_array_equal(z['mit'][0],ref['other_mit'][j,2])
        # Recorded targets enter only the conditional replay after the closed predictions are complete.
        c=raw['target_board_ns']
        sl=slice(c.searchsorted(at-30*MS),c.searchsorted(at+200*MS))
        t=c[sl]-at
        y=raw['target'][sl][:,order,:6]
        variants={}
        replay=[]
        for reset,par in zip(resets,plans):
            r=reset.last
            d,a=par[-2:]
            if d not in variants:variants[d]=prior.delayed(t,y,r.delay[:,0])
            cmd=variants[d]
            if a:
                cmd=cmd.copy()
                prev=prior.held(t,y,(np.arange(400)-d-4)*STEP)
                cmd[:,-4:,1]+=a*(prev[:,-4:,1]-cmd[:,-4:,1])
            replay.append(prior.replay(r,obs,clock,i,cmd))
        np.testing.assert_array_equal(replay[0],ref['sim'][j,15])
        k=proxy['t'].searchsorted(at+20*MS,'right')-1
        supported=k>=0 and 0<=at+20*MS-proxy['t'][k]<=4*MS
        z.update(replay=np.stack(replay),truth=ref['actual'][j],gyro=ref['gyro'][j],
            support=proxy['label'][k,[0,2,1,3]] if supported else np.full(4,2),proxy_ns=proxy['t'][k] if supported else -1)
        rows.append(z)
    file=dest/(tag+'.npz')
    with file.open('xb')as h:
        np.savez_compressed(h,**{k:np.stack([r[k]for r in rows])for k in rows[0]},params=plans,models=NAMES,axes=b['axis_names'])
    print(tag,len(rows),file.stat().st_size,flush=True)
    return dict(source=n,segment=tag,n=len(rows),file=file.name,sha256=sha(file),prior=item['sha256'],raw=item['raw'],cmd=item['cmd'])

def errors(z,key):
    pred=z[key][:,:,1:]
    v=pred[:,:,:,38:42]-z['truth'][:,None,:,12:,1]
    q=pred[:,:,:,10:22]-z['truth'][:,None,:,:12,0]
    g=pred[:,:,:,7:10]-z['gyro'][:,None]
    return v,q,g

def select(dest):
    groups=defaultdict(list)
    for r in read(dest/'轨迹.csv'):
        with np.load(dest/r['file'])as z:
            err=errors(dict(z),'sim')
        groups[r['source']].append(np.stack([np.mean(x[:,:,[0,4,9]]**2,axis=3)for x in err],axis=3))
    data={n:np.concatenate(v).mean(0)**.5 for n,v in groups.items()}
    w,a=choose(data)
    csv_out(dest/'开发指标.csv',[dict(source=n,model=m,ms=h,wheel=x[0],leg=x[1],gyro=x[2])
       for n,v in data.items()for m,r in zip(NAMES,v)for h,x in zip([20,100,200],r)])
    return dict(guarded=NAMES[w],unrestricted=NAMES[a])

def run(inputs,old,out,stage):
    train=stage=='train'
    require(stage in ('train','review'),'stage')
    files=[Path(__file__),Path(__file__).with_name('torque.py'),WORK/'plan.md',Path(prior.__file__)]
    settings=dict(train=list(TRAIN),review=list(TEST),code={str(p.relative_to(ROOT)):sha(p)for p in files},
        reference=sha(old/'冻结.json'),mujoco=mj.__version__,numpy=np.__version__)
    if train:
        out.mkdir()
        write(out/'设计.json',settings)
    else:
        lock=load(out/'冻结.json')
        require(load(out/'设计.json')==settings and sha(out/'设计.json')==lock['design']
            and sha(out/'开发/轨迹.csv')==lock['index'] and sha(out/'开发/开发指标.csv')==lock['score'],'lock')
    name='开发' if train else '复验'
    dest=out/name
    dest.mkdir()
    cases=[(n,j)for n in (TRAIN if train else TEST)for j in range(1+int(n.startswith('D')))]
    fv=regress(inputs,dest,cases,None if train else lock['readout'])
    plans=[config(k,fv[0])for k in NAMES]
    jobs=[(inputs,old/name,dest,n,j,plans)for n,j in cases]
    with ProcessPoolExecutor(max_workers=3)as pool:idx=list(pool.map(trial,jobs))
    require(sum(r['n']for r in idx)==(169 if train else 161),'count')
    csv_out(dest/'轨迹.csv',idx)
    if train:
        frozen=dict(readout=fv,index=sha(dest/'轨迹.csv'),design=sha(out/'设计.json'),**select(dest),
                    score=sha(dest/'开发指标.csv'),parameters=dict(zip(NAMES,plans)))
        write(out/'冻结.json',frozen)
        print(frozen)
if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,files)),Path(old),Path(out),stage)
