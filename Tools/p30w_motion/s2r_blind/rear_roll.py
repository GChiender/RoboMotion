"""One-step state interventions on given-MIT replays, no actuator interfaces."""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from s2r_impact.axle_roll import q,e,p,b,change
from .rear_state import HEIGHTS,MODES,NS,STEP,START,require,orientation,sample,replace
g,mj=p.g,b.mj
ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'unit_tests/task_p30w_s2r_impact/axle/正式'
PLAN=ROOT/'unit_tests/task_p30w_s2r_blind/rear/plan.md'
CHECK='0bdd8a9ba74eedfe6d7198b1a21ae6592e02645b55bf49ce2a6879236cc6ab74'

def checked(path):
    receipt=OLD/'核验.json'
    require(e.sha(receipt)==CHECK,'invalid source index')
    key=path.relative_to(OLD).as_posix()
    require(e.sha(path)==json.loads(receipt.read_text())['files'][key],'invalid source '+key)
    return path

def obs(meas,at,B,S):
    a=meas['imu']
    h=np.c_[orientation(a[:,[9,6,7,8]]),a[:,3:6]]
    row=sample(meas['imu_ns'],h,at,10*NS)
    rot,rate=g.mo(row[:4]/np.linalg.norm(row[:4]),row[4:],B,S,False)
    joints=sample(meas['state_ns'],meas['state'][:,:,:2],at,4*NS)
    return np.r_[rot,rate],joints

def branch(w,d,axes,mask,level,sensors):
    scratch=copy.copy(d)
    if not mask:return scratch,0.
    qpos=np.r_[d.qpos[:7],d.qpos[w.qi]]
    qvel=np.r_[d.qvel[:6],d.qvel[w.vi]]
    a,b_=replace(mask,qpos,qvel,*sensors)
    scratch.qpos[:7],scratch.qpos[w.qi]=a[:7],a[7:]
    scratch.qvel[:6],scratch.qvel[w.vi]=b_[:6],b_[6:]
    require(level in HEIGHTS,'height')
    dz=0.
    if level=='lowest' and mask&5:
        def gap(state):
            mj.mj_fwdPosition(w.model,state)
            return min(g.contact(w.model,state,axes)[1])
        base=gap(copy.copy(d))
        dz=base-gap(scratch)
        scratch.qpos[2]+=dz
        require(abs(gap(scratch)-base)<1e-10,'clearance')
    return scratch,dz

def rollout(w,d,B,S,tape,ids):
    m=w.model
    a=SimpleNamespace(data=d,qi=w.qi,vi=w.vi)
    def record():
        z=b.record(a)
        z[3:7],z[7:10]=g.mo(d.qpos[3:7],d.qvel[3:6],B,S,True)
        return np.r_[z,d.qvel[:3]]
    rows=[record()]
    normal=np.zeros((40,4))
    controls=[]
    for i,u in enumerate(tape):
        x,v,ff,kp,kd,peak=u.T
        limit=np.minimum(peak,w.limit)
        tau=ff+kp*(x-d.qpos[w.qi])+kd*(v-d.qvel[w.vi])
        d.ctrl[w.ai]=np.clip(tau,-limit,limit)
        controls.append(d.ctrl[w.ai].copy())
        mj.mj_step(m,d)
        for j,c in enumerate(d.contact):
            require(c.geom1==0 and c.geom2 in ids,'non-wheel')
            f=np.empty(6)
            mj.mj_contactForce(m,d,j,f)
            normal[i,ids.index(c.geom2)]+=f[0]
        rows.append(record())
    require(not any(x.number for x in d.warning) and np.isfinite(rows).all(),'solver')
    return np.array(rows),normal,np.array(controls)

def prepare(main,old,dest):
    for k,r,j,order,path in q.events(main,old):
        if k not in q.TRAIN+q.REVIEW:continue
        at=r['target_board_ns'][j]
        folder=OLD/('dev' if k in q.TRAIN else 'review')
        with np.load(checked(folder/(k+'_given.npz'))) as raw,np.load(checked(folder/(k+'_measured.npz'))) as data:
            meas=dict(data)
            require(at==meas['at']==raw['at'],'trigger')
            np.testing.assert_array_equal(raw['order'],order)
            require(list(raw['axes'])==list(meas['axes'])==[e.AXES[i]for i in order],'axis')
            for tag in ('imu','state'):
                times=r[tag+'_board_ns']-at
                keep=(times>0)&(times<=200*NS)
                np.testing.assert_array_equal(meas[tag+'_ns'],times[keep])
                truth=r[tag][keep]
                np.testing.assert_array_equal(meas[tag],truth[:,order] if tag=='state' else truth)
            np.testing.assert_array_equal(meas['ref'],r['target'][q.ids(r,j)][:,order,:6])
            clocks=r['target_board_ns']
            stamps=at+p.td[:-1,None]-raw['lag'][None,:]*STEP
            picked=clocks.searchsorted(stamps,'right')-1
            require(picked.min()>=0 and (stamps-clocks[picked]).max()<4*NS,'MIT support')
            tape=r['target'][picked,order,:6]
            for mode in MODES:np.testing.assert_array_equal(tape,raw[mode+'_given_tape'])
            yield k,at,order,folder,b.prefix(r,at),tape,e.sha(path),dest

def simulate(job):
    k,at,order,folder,h,tape,digest,dest=job
    with np.load(checked(folder/(k+'_given.npz'))) as raw,np.load(checked(folder/(k+'_measured.npz'))) as data:
        z=dict(raw);meas=dict(data)
    eng=p.s.world()
    original=eng.world.model
    axes=list(z['axes'])
    saved={'at':at,'axes':axes,'tape':tape,'start_ns':START}
    for mode in MODES:
        require(change(eng,original,mode)==.003,'depth')
        w,d,ids,meta,B,S=p.y.f.setup(eng.world,h,at,order,axes,z['par'],'plane_normal')
        dense=z[mode+'_given_dense'];loads=z[mode+'_given_loads']
        def check(start,trace):
            y,n,c=trace
            np.testing.assert_array_equal(y[:,:42],dense[start:start+41])
            np.testing.assert_array_equal(n,loads[start:start+40,:,0])
            q_,v,ff,kp,kd,lim=tape[start:start+40].transpose(2,0,1)
            expected=np.clip(ff+kp*(q_-y[:-1,10:26])+kd*(v-y[:-1,26:42]),-np.minimum(lim,w.limit),np.minimum(lim,w.limit))
            np.testing.assert_array_equal(c,expected)
        first=rollout(w,d,B,S,tape[:40],ids)
        check(0,first)
        for key,part in zip(('first','loads','torque'),first):saved[mode+'_'+key]=part
        traces=[];forces=[];ctrl=[];heights=[]
        for stamp in START:
            start=int(stamp//STEP)
            sensors=obs(meas,stamp,B,S)
            subset=tape[start:start+40]
            for level in HEIGHTS:
                for mask in range(16):
                    fork,dz=branch(w,d,axes,mask,level,sensors)
                    roll=rollout(w,fork,B,S,subset,ids)
                    if not mask:check(start,roll)
                    traces.append(roll[0]);forces.append(roll[1]);ctrl.append(roll[2]);heights.append(dz)
            check(start,rollout(w,d,B,S,subset,ids))
        for key,rows in zip(('dense','normal','motor','dz'),(traces,forces,ctrl,heights)):
            a=np.asarray(rows)
            view=a.reshape((len(START),len(HEIGHTS),16)+a.shape[1:])
            np.testing.assert_array_equal(view[:,0,[0,2,8,10]],view[:,1,[0,2,8,10]])
            saved[mode+'_'+key]=view
    out=dest/(k+'.npz')
    with out.open('xb') as f:np.savez_compressed(f,**saved)
    print(k,digest[:12],e.sha(out)[:12],flush=True)
    return dict(case=k,source=digest,group=folder.name,file=out.name,digest=e.sha(out))

def launch(main,old,dest):
    jobs=list(prepare(main,old,dest))
    require(tuple(j[0]for j in jobs)==('D1L','D1R','D2L','D2R','CL2','CR1','CL3','CR2'),'cases')
    dest.mkdir()
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(simulate,jobs))
    here=Path(__file__).resolve()
    e.write(dest/'分叉.json',dict(jobs=rows,prior=CHECK,simulation_only=True,causal=False,
        mujoco=mj.__version__,numpy=np.__version__,masks=16,segments=9,heights=HEIGHTS,modes=MODES,
        code={item.name:e.sha(item)for item in (PLAN,here,here.with_name('rear_state.py'),Path(p.y.f.__file__),Path(b.__file__))}))

if __name__=='__main__':launch(*map(Path,sys.argv[1:]))
