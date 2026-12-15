"""Autonomous predictions and controlled substitutions, separated by an explicit input boundary."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r_settle import short as s
from s2r_contact import transfer
from s2r_contact.catalog import require,sha,write,load,read,csv_out
from s2r_traction.grid import W
from s2r_dispatch.initial_run import reference
from .wheel import STEP,MS,SPECS,mix,held

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'unit_tests/task_p30w_s2r_async/wheel'
s.au.WORK=s.e.SCRATCH=s.policy_clock.WORK=WORK
SLOTS=np.arange(400)
H=np.arange(40,401,40)
TRAIN=('D1','CL2','CR1')
TEST=('D2','CL3','CR2')

def initialize(reset,req,board,obs,clock,i,fit):
    delta,first=clock
    new=reset.last is None
    if new:reset.last,_=s.e.create(req,board,1450,delta)
    r,_=reset.create(req,board,1450,delta)
    if new and fit&2:
        transfer.set_spin(r.world.model,W)
    if new and fit&1:
        r.delay[-4:]=11
    require(r.delay[:,0].tolist()==[8]*4+[0]*8+[11*(fit&1)]*4,'model clocks')
    n=2*i
    r.fire[n-10:]=s.timing.cycle(r.walking[n-10:],first)
    require(r.walking[n-11:].all(),'walk only')
    s.state.install(r,i,dict(obs,t=obs['t']+delta),'z',True,-.003)
    slots=(r.ticks[n:-2]-board[i]+STEP//2)//STEP
    require(0<=slots[0]<=20 and np.all(np.diff(slots)==20),'clock')
    prev=int(slots[0])-40+(0 if first else 20)
    return r,slots,prev

def predict(reset,req,board,obs,clock,i,fit):
    r,slots,prev=initialize(reset,req,board,obs,clock,i,fit)
    w,d=r.world,r.data
    targets=[]
    states=[s.e.record(r)]
    old,new=obs['prior'][-1],obs['mit']
    pub={t:k for k,t in enumerate(slots)}
    sensor=set(slots-4)
    imu=set(slots-10)
    for j in range(401):
        if j in sensor:
            r.pos,r.vel=d.qpos[w.qi],d.qvel[w.vi]
        if j in imu:r.omega,r.down=d.qvel[3:6].copy(),w.gravity()
        if j in pub:
            k=pub[j]+2*i
            old=new
            if r.fire[k]:
                new=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[k]])
            w.previous=new
            r.targets.append(new)
            targets.append(new)
            prev=j
        if j==400:break
        r._advance(s.e.held(r.delay,new,old,j-prev),1)
        if j%40==39:states.append(s.e.record(r))
    require(len(targets)==20 and not any(g.number for g in d.warning),'unstable')
    return np.stack(states),np.stack(targets),slots

def delayed(t,x,delay):
    out=np.empty((400,16,6),dtype=float)
    for age in np.unique(delay):
        mask=delay==age
        out[:,mask]=held(t,x[:,mask],(SLOTS-age)*STEP)
    return out

def replay(r,obs,clock,i,commands):
    s.state.install(r,i,dict(obs,t=obs['t']+clock[0]),'z',True,-.003)
    cuts=np.unique(np.r_[0,H,1+np.flatnonzero(np.any(np.diff(commands,axis=0)!=0,axis=(1,2)))])
    out=[s.e.record(r)]
    for a,b in zip(cuts,cuts[1:]):
        r._advance(commands[a],b-a)
        if b%40==0:out.append(s.e.record(r))
    require(len(out)==11 and not any(g.number for g in r.data.warning),'integration')
    return np.stack(out)

def closed(raw,at,onset,order,i,resets):
    pre=s.state.cut(raw,at)
    obs=s.state.estimate(pre,at,onset,order)
    clock=s.timing.anchor(obs['times'],at)
    c=raw['cmd_board_ns']
    k=c.searchsorted(at)
    req=s.hold(c[:k],raw['cmd'][:k],at,200*MS)
    board=at+np.arange(-i,11)*20*MS
    require(max(*obs['last'],c[k-1])<at,'real input')
    modes=[predict(x,req,board,obs,clock,i,h) for h,x in enumerate(resets)]
    for m in modes[1:]:np.testing.assert_array_equal(modes[0][2],m[2])
    return obs,clock,modes

def one(job):
    inputs,old,dest,n,side=job
    tag=s.a.signed(n,side)
    ref=reference(old,tag)
    raw,b=s.state.source(inputs,n)
    order=b['order'].argsort()
    resets=[s.Reset() for _ in range(4)]
    out=[]
    for j,i in enumerate(s.windows(b['board'],*b['edges'][side])):
        at=int(b['board'][i])
        obs,clock,modes=closed(raw,at,int(b['edges'][0,0]),order,i,resets)
        ss=modes[0]
        np.testing.assert_array_equal(ss[0],ref['sr9_sim'][j])
        np.testing.assert_array_equal(ss[1],ref['sr9_mit'][j])
        # Real commands become accessible ONLY here. No real state until scoring below.
        t=raw['target_board_ns']
        sl=slice(t.searchsorted(at-30*MS),t.searchsorted(at+200*MS))
        c=t[sl]-at
        y=raw['target'][sl][:,order,:6]
        require(np.max(np.diff(c))<=4*MS and c[0]<-10*MS and c[-1]>=196*MS,'MIT freshness')
        prev=int(ss[2][0])-40+(0 if clock[1] else 20)
        gt=np.r_[-100,prev,ss[2]]*STEP
        gx=np.concatenate([obs['prior'][-1:],obs['mit'][None],ss[1]])
        states=[]
        for h,rst in enumerate(resets):
            r=rst.last
            d=r.delay[:,0]
            recorded=delayed(c,y,d)
            simulated=delayed(gt,gx,d)
            for code in range(4):
                z=replay(r,obs,clock,i,mix(simulated,recorded,code))
                if not h and not code:np.testing.assert_array_equal(z,ss[0])
                states.append(z)
            if h:
                fgx=gx.copy()
                fgx[2:]=modes[h][1]
                np.testing.assert_array_equal(replay(r,obs,clock,i,delayed(gt,fgx,d)),modes[h][0])
        states.extend(m[0] for m in modes[1:])
        # Score using observation times at or before each 20-ms board endpoint.
        board=at+H*STEP
        st=raw['state_board_ns']
        idx=st.searchsorted(board,'right')-1
        sample=raw['state'][idx][:,order]
        age=board-st[idx]
        require(age.max()<=4*MS and np.all(sample[:,:,5]==4096) and not sample[:,:,6].any(),'health')
        speed=sample[:,12:,1]
        np.testing.assert_array_equal(speed[:,[0,2,1,3]],ref['actual'][j,:,3::4])
        torque_target=held(c,y[:,12:],st[idx]-at-11*STEP)
        require(np.all(torque_target[:,:,[0,2,3]]==0) and np.all(torque_target[:,:,4]==3),'wheel mode')
        out.append(dict(start=at,board=board,last=np.r_[obs['last'],raw['cmd_board_ns'][raw['cmd_board_ns'].searchsorted(at)-1]],
             sim=np.stack(states),target=held(c,y,H*STEP-1),ticks=ss[2],mit=ss[1],other_mit=np.stack([m[1] for m in modes[1:]]),
             actual=sample[:,:,:3],age=age,gyro=ref['gyro'][j],tau_target=torque_target[:,:,1]))
    path=dest/(tag+'.npz')
    require(len(out)==len(ref['start_ns']),'count')
    with path.open('xb')as f:
        np.savez_compressed(f,**{k:np.stack([x[k] for x in out]) for k in out[0]},models=SPECS,axes=b['axis_names'])
    print(tag,len(out),flush=True)
    return dict(source=n,segment=tag,n=len(out),file=path.name,sha256=sha(path),previous=sha(old/path.name),
                raw=b['proof']['raw'],cmd=b['proof']['cmd'])

def run(inputs,old,out,stage):
    train=stage=='train'
    require(stage in ('train','review'),'stage')
    files=[Path(__file__),Path(__file__).with_name('wheel.py'),WORK/'plan.md',WORK/'extension.md']+[
        Path(x.__file__) for x in (s,s.e,s.state,s.timing,transfer)]
    spec=dict(train=TRAIN,review=TEST,models=SPECS,fit1=W,numpy=np.__version__,mujoco=mj.__version__,
              code={str(p.relative_to(ROOT)):sha(p) for p in files},reference=sha(old/'轨迹.csv'))
    if train:
        out.mkdir()
        write(out/'设计.json',spec)
    else:
        freeze=load(out/'冻结.json')
        import json
        require(load(out/'设计.json')==json.loads(json.dumps(spec)) and freeze['design']==sha(out/'设计.json')
                and freeze['development']==sha(out/'开发/轨迹.csv'),'changed')
    dest=out/('开发' if train else '复验')
    dest.mkdir()
    jobs=[(inputs,old,dest,n,j) for n in (TRAIN if train else TEST) for j in range(2 if n.startswith('D') else 1)]
    with ProcessPoolExecutor(max_workers=3)as pool:rows=list(pool.map(one,jobs))
    require(sum(r['n'] for r in rows)==(169 if train else 161),'scope')
    csv_out(dest/'轨迹.csv',rows)
    if train:write(out/'冻结.json',dict(design=sha(out/'设计.json'),development=sha(dest/'轨迹.csv'),tuned=False))

if __name__=='__main__':
    *args,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,args)),Path(old),Path(out),stage)
