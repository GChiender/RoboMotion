"""Reconstruct causal initial velocities. Keep all four groups aligned to the board clock."""
from .source import *
from .fusion import combine,estimate
from s2r_hipphase import plant_run as ref
from s2r_hipphase.plant_math import arm_tape,seeds,shifted,MS,STEP,WINDOW
from s2r_coast.load_contact import jac,points,normals
from s2r_wheelhold.mitplant_run import replay
from s2r_rebound.real_run import digest
from concurrent.futures import ProcessPoolExecutor
import mujoco as mj
import numpy as np
import json,sys,time,multiprocessing,copy
FIELDS=('hip','leg8','wheel','gyro','tilt','worst')
def material(w,ids,t,imu,jt,states):
    index=jt.searchsorted(t,side='right')-1
    require(index.min()>=0 and (t-jt[index]).max()<=4*MS,'feedback timing')
    m=w.model
    d=mj.MjData(m)
    vel=[];gap=[]
    for im,j in zip(imu,states[index],strict=True):
        d.qpos[3:7]=im[[9,6,7,8]]/np.linalg.norm(im[6:10])
        d.qpos[w.qi]=j[:,0]
        d.qvel[3:6]=im[3:6]
        d.qvel[w.vi]=j[:,1]

        mj.mj_fwdPosition(m,d)
        centre,edge=points(m,d,ids)
        vel.append(-jac(m,d,ids,centre)@d.qvel)
        gap.append(edge[:,2])
    h,v=map(np.array,[gap,vel])
    return estimate(t,imu,h,v),h[-1]-min(h[-1]),digest(t,imu,jt[index],states[index])
def window(k,offset,n,b,t,w,ids,z,it,imu,jt,j,tx,u,on,off):
    i=it.searchsorted(b)
    need=i>=24 and it[i]==b
    require(need,'IMU clock')
    v,gap,h=material(w,ids,it[i-24:i+1],imu[i-24:i+1],jt,j)
    main,_=ref.dr.s.initialize(w,ids,imu[i],*j[jt.searchsorted(t),:,:2].T,1)
    np.testing.assert_allclose(main.qvel[:3],v['four'],rtol=0,atol=1e-10)
    v['four']=main.qvel[:3].copy()
    clock=b+np.arange(WINDOW//STEP)*STEP
    raw,full=[arm_tape(arm,b,clock,tx,u,z['tick'],z['mit']) for arm in ('record','free')]
    key=dict(clip=k,grid=offset,part=ref.PHASES[3*(n-on)//(off-on)],ms0=(n-on)//MS,b_ns=b,j_ns=t)
    rows=[];trace=[];mapping={int(g):i for i,g in enumerate(ids)}
    for name,velocity,mask in [(a,x,0) for a,x in v.items()]+[('mix'+str(y),v['four'],y) for y in range(1,8)]:
        d=copy.copy(main)
        d.qvel[:3]=velocity
        if name not in ('zero','four') and not mask:
            mj.mj_forward(w.model,d);d.qacc_warmstart[:]=0.
        command=combine(raw,full,mask)
        loads=np.zeros((len(clock),4))
        def observe(i,state):
            loads[i]=normals(w.model,state,mapping)
            require(abs(loads[i].sum()-state.qfrc_constraint[2])<1e-5,'extra contact')
        x,tau=replay(w,d,command,observe)
        met=ref.compare(dict(**key,arm=name),jt,j,it,imu,clock,x)
        rows.extend(met)
        id0=digest(d.qpos,d.qvel,d.qacc_warmstart)
        id1=digest(clock,command)
        id2=digest(x,tau,loads)
        if name in ('four','zero','mix1','mix7'):
            base=prior[k,offset,b,dict(four='record',zero='zero',mix1='hips',mix7='free')[name]]
            require([id0,id1,id2]==[base[n] for n in ('initial','tape','trace')],'prefix, tape, output')
        trace.append(dict(**key,arm=name,history=h,vx=velocity[0],vy=velocity[1],vz=velocity[2],
          load_N=loads.sum(1).mean(),active=np.mean((loads>10).sum(1)),initial=id0,tape=id1,result=id2,
          **{'gap_'+s:gap[i]*1e3 for i,s in enumerate(ref.LEGS)},
          **{'force_'+s:loads[:,i].mean() for i,s in enumerate(ref.LEGS)}))
    return rows,trace
def one(clip):
    k,on,off,r,a,perm,gaps,_=clip
    z,state,_=ref.plant.predict(k,r,a,set())
    base=next(x for x in read(ref.OLD) if x['clip']==k)
    require(digest(z['history'],z['mit'])==base['forecast'],'forecast')
    w=state['world']
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt,j=r['send_ns'],r['state'][:,perm]
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    items=[]
    for offset,fn in [(0,seeds),(100,shifted)]:
        for n,b,t in fn(it,jt,tx,on,off):
            items.append(window(k,offset,n,b,t,w,ids,z,it,imu,jt,j,tx,u,on,off))
    print(k,len(items),flush=True)
    return items
def run(dest,n):
    global prior
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    prior={(r['clip'],offset,int(r['b_ns']),r['arm']):r for offset in [0,100] for r in
       read(OLD.parent/'plant/正式'/('错相轨迹.csv' if offset else '轨迹.csv'))}
    jobs,files=ref.rec.records()
    clips=[ref.rec.extract(*j) for j in jobs]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        results=list(pool.map(one,clips))
    dest.mkdir()
    rows,trace=([r for group in results for item in group for r in item[i]] for i in [0,1])
    require(len(rows)==2*len(trace)==297*18*2,'cases')
    dump(dest/'逐窗.csv',rows)
    dump(dest/'初速.csv',trace)
    put(dest/'方案.json',dict(parent=PIN,files=files,code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('fusion.py'),HERE/'plan.md']},
        cases=len(trace),matched=297*4,mujoco=mj.__version__))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
