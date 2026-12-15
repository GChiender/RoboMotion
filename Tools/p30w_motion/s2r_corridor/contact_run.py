"""Free-base causal evaluation. Load and slip proxies never enter the actor."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from s2r_drift import torque_run as base
from s2r_drift.torque_run import s,read,write,load,sha,csv_out,require,ROOT,mj,MS,STEP,series,body,TRAIN,TEST,RMS
from .contact import phase,near,mount,GRID,choose
WORK=ROOT/'unit_tests/task_p30w_s2r_corridor/contact'
s.au.WORK=s.e.SCRATCH=s.policy_clock.WORK=WORK
NAMES=list(GRID)
PERM=[0,2,1,3]

def predict(reset,req,board,obs,clock,i,name,R):
    t,a,width,ratio,sign=GRID[name]
    rot=R if sign>0 else R.T
    if sign:obs=dict(obs,imu=mount(obs['imu'],rot))
    init=lambda:base.initialize(reset,req,board,obs,clock,i,base.config('fit1',0.))
    if reset.last is None:
        r,_,_=init()
        m=r.world.model
        require(m.opt.impratio==100 and m.opt.cone==1 and m.geom(0).name=='floor','defaults')
        m.opt.impratio=ratio
        for g in [0,*r.wheel_ids]:
            np.testing.assert_array_equal(m.geom(g).solimp,[.9,.95,.001,.5,2])
            np.testing.assert_array_equal(m.geom(g).solref,[.005,1])
            m.geom(g).solimp[[0,2]]=[a,width]
            m.geom(g).solref[0]=t
    r,slots,prev=init()
    w,d=r.world,r.data
    states=[s.e.record(r)]
    targets=[]
    old,new=obs['prior'][-1],obs['mit']
    pub={t:k for k,t in enumerate(slots)}
    sensor=set(slots-4);imu=set(slots-10)
    force=np.zeros(6)
    contact=np.zeros((41,4,3))
    frame=np.empty((41,45))
    for j in range(401):
        if j in sensor:r.pos,r.vel=d.qpos[w.qi],d.qvel[w.vi]
        if j in imu:
            r.omega,r.down=d.qvel[3:6].copy(),w.gravity()
            if sign:r.omega,r.down=rot.T@r.omega,rot.T@r.down
        if j in pub:
            k=pub[j]+2*i
            old=new
            if r.fire[k]:new=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[k]])
            w.previous=new
            r.targets.append(new)
            targets.append(new)
            prev=j
        if j==400:break
        if j<=40:
            frame[j,:7]=d.qpos[:7]
            frame[j,7:10]=d.qvel[3:6]
            frame[j,10:26]=d.qpos[w.qi]
            frame[j,26:42]=d.qvel[w.vi]
            frame[j,42:]=d.qvel[:3]
        r._advance(s.e.held(r.delay,new,old,j-prev),1)
        if j<=40:
            for k in range(d.ncon):
                c=d.contact[k]
                g,h=c.geom
                idx=r.wheel_ids.get(h if g==0 else g if h==0 else -1)
                if idx is None:continue
                mj.mj_contactForce(w.model,d,k,force)
                if force[0]<=0.:continue
                z=c.efc_address
                require(c.dim==3 and z>=0,'contact')
                v=d.efc_vel[z+1:z+3]
                contact[j,idx,0]+=force[0]
                contact[j,idx,1:]+=((1 if g==0 else -1)*force[0])*(v@c.frame.reshape(3,3)[1:,:2])
        if j%40==39:states.append(s.e.record(r))
    require(len(targets)==20 and not any(g.number for g in d.warning),'solver')
    states=np.stack(states)
    if sign:states[:,7:10]=states[:,7:10]@rot
    return states,np.stack(targets),contact,frame

def closed(raw,at,onset,order,i,resets,R):
    obs=s.state.estimate(s.state.cut(raw,at),at,onset,order)
    clock=s.timing.anchor(obs['times'],at)
    c=raw['cmd_board_ns']
    k=c.searchsorted(at)
    req=s.hold(c[:k],raw['cmd'][:k],at,200*MS)
    board=at+np.arange(-i,11)*20*MS
    require(max(*obs['last'],c[k-1])<at,'prefix')
    sims=[predict(x,req,board,obs,clock,i,name,R) for x,name in zip(resets,NAMES,strict=True)]
    sim,mit,aux,frame=[np.stack(z) for z in zip(*sims)]
    return dict(start=at,sim=sim,mit=mit,aux=aux,frame=frame,cutoff=np.r_[obs['last'],c[k-1]])

def trial(job):
    inputs,old,dest,n,side,R=job
    raw,b,ix,_,_=series(inputs,n,side)
    tag=s.a.signed(n,side)
    item=next(r for r in read(old/'轨迹.csv')if r['segment']==tag)
    require(sha(old/item['file'])==item['sha256'],'reference')
    with np.load(old/item['file'])as f:ref=dict(f)
    order=b['order'].argsort()
    resets=[s.Reset()for _ in NAMES]
    p=body.load(inputs[0],tag)
    np.testing.assert_array_equal(p['R'],R)
    rows=[]
    for j,i in enumerate(ix):
        at=int(b['board'][i])
        v=closed(raw,at,int(b['edges'][0,0]),order,i,resets,R)
        require(at==ref['start'][j],'start')
        np.testing.assert_array_equal(v['sim'][0],ref['sim'][j,0])
        np.testing.assert_array_equal(v['mit'][0],ref['mit'][j,0])
        aux=v.pop('aux')
        frame=v.pop('frame')
        avg=aux[:,:40,:,0].mean(1)
        np.testing.assert_allclose(avg[0],ref['normal'][j,0],rtol=1e-10,atol=1e-10)
        t=ref['proxy_ns'][j]
        k=phase(at,t)
        proxy=np.full((3,4),np.nan)
        if k>=0:
            q=p['t'].searchsorted(t)
            require(p['t'][q]==t,'timestamp')
            proxy=np.stack([p[f][q,PERM]for f in ('gap','balance','command')])
        v.update(normal=avg,proxy=proxy,proxy_ns=t,step=k,aux=aux[:,k] if k>=0 else np.full_like(aux[:,0],np.nan),
                 frame=frame[:,k] if k>=0 else np.full_like(frame[:,0],np.nan),truth=ref['truth'][j],gyro=ref['gyro'][j])
        rows.append(v)
    file=dest/(tag+'.npz')
    with file.open('xb')as h:
        np.savez_compressed(h,**{k:np.stack([r[k]for r in rows])for k in rows[0]},R=R,models=NAMES,axes=b['axis_names'])
    print(tag,len(rows),file.stat().st_size,flush=True)
    return dict(source=n,segment=tag,n=len(rows),file=file.name,sha256=sha(file),prior=item['sha256'],raw=item['raw'],cmd=item['cmd'])

def gather(dest):
    groups=defaultdict(list)
    for r in read(dest/'轨迹.csv'):
        require(sha(dest/r['file'])==r['sha256'],'file')
        with np.load(dest/r['file'])as z:groups[r['source']].append(dict(z))
    for n,parts in groups.items():
        yield n,{k:np.concatenate([p[k]for p in parts])for k in parts[0] if k not in ('models','R','axes')}

def select(dest):
    data={}
    rows=[]
    for n,z in gather(dest):
        v,q,g=base.errors(z,'sim')
        m=near(*z['proxy'].transpose(1,0,2))
        data[n]=np.array([[RMS(x[0][:,0][m]),RMS(x[0][:,0])]+[RMS(y[:,j])for y in x for j in [4,9]]
                         for x in zip(*[y.swapaxes(0,1)for y in [v,q,g]])])
        for name,row in zip(NAMES,data[n]):
            rows.append(dict(source=n,model=name,count=int(m.sum()),**dict(zip('near20 all20 v100 v200 q100 q200 g100 g200'.split(),row))))
    csv_out(dest/'指标.csv',rows)
    return data

def run(inputs,old,out,stage):
    train=stage=='train'
    require(stage in ('train','review'),'stage')
    files=[Path(__file__),Path(__file__).with_name('contact.py'),WORK/'plan.md',Path(base.__file__)]
    R=body.load(inputs[0],'D1L')['R']
    settings=dict(train=list(TRAIN),review=list(TEST),code={str(p.relative_to(ROOT)):sha(p)for p in files},
        reference=sha(old/'冻结.json'),mujoco=mj.__version__,numpy=np.__version__,R=R.tolist(),
        params={n:list(p) for n,p in GRID.items()},inputs=sha(inputs[0]/'inputs.json'))
    if train:
        out.mkdir()
        write(out/'设计.json',settings)
    else:
        lock=load(out/'冻结.json')
        require(load(out/'设计.json')==settings and sha(out/'设计.json')==lock['design']
            and sha(out/'开发/轨迹.csv')==lock['index'] and sha(out/'开发/指标.csv')==lock['score'],'lock')
    name='开发' if train else '复验'
    dest=out/name
    dest.mkdir()
    jobs=[(inputs,old/name,dest,n,j,R)for n in (TRAIN if train else TEST)for j in range(1+int(n.startswith('D')))]
    with ProcessPoolExecutor(max_workers=4)as pool:idx=list(pool.map(trial,jobs))
    require(sum(r['n']for r in idx)==(169 if train else 161),'count')
    csv_out(dest/'轨迹.csv',idx)
    data=select(dest)
    if train:
        a,b,cost,ok=choose(data)
        frozen=dict(index=sha(dest/'轨迹.csv'),design=sha(out/'设计.json'),guarded=NAMES[a],free=NAMES[b],
                   score=sha(dest/'指标.csv'),cost=dict(zip(NAMES,cost.tolist())),allowed=dict(zip(NAMES,ok.tolist())))
        write(out/'冻结.json',frozen)
        print(frozen)
if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,files)),Path(old),Path(out),stage)
