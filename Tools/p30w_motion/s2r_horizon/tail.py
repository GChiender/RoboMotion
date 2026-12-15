"""Post hoc paired interventions in simulated MIT tapes. No real device adapters."""
import sys,copy
from types import SimpleNamespace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_jointloop import phase as p
from s2r.native import record
from s2r import yaw
from .drive_tape import ids
from .trials import require,m,csv_out,gate
from s2r_mission.branch import read
import numpy as np

GROUPS={'sim':(), 'wheel':(3,), 'leg':(0,1,2), 'all':(0,1,2,3),
        'hip':(0,), 'thigh':(1,), 'calf':(2,), 'upper':(0,1)}
PRE=(0,200,600)


def blend(model,measured,group):
    require(model.shape==measured.shape and model.ndim==3 and model.shape[1:]==(16,6)
            and np.isfinite(model).all() and np.isfinite(measured).all(),'tape shape')
    out=model.copy()
    for g in GROUPS[group]:out[:,4*g:4*g+4]=measured[:,4*g:4*g+4]
    return out


def capture(engine,z,wanted):
    chunks=[];states={}
    advance=engine._advance
    def step(mit,n):
        chunks.append(np.repeat(mit[None,:,:],n,axis=0))
        advance(mit,n)
    engine._advance=step
    for k,row in enumerate(z['sim']):
        require(np.array_equal(record(engine),row),'SR9 body '+str(k))
        if k in wanted:states[k]=copy.copy(engine.world.data)
        engine.step(None)
    require(np.array_equal(engine.targets,z['sim_mit']),'SR9 policy output')
    all_commands=np.concatenate(chunks)
    require(len(all_commands)==len(z['sim'])*40,'clock')
    return all_commands,states


def fork(src,template,applied):
    # Copy the solver warm state. Calculate feedback from the evolving branch, not archived q.
    w=src.world
    a=SimpleNamespace(data=copy.copy(template),qi=src.qi,vi=src.vi)
    rows=[record(a)]
    d=a.data
    clipped=0
    for j,command in enumerate(applied):
        q,v,ff,kp,kd,peak=command.T
        lim=np.minimum(peak,w.limit)
        torque=ff+kp*(q-d.qpos[a.qi])+kd*(v-d.qvel[a.vi])
        clipped+=int((abs(torque)>lim).any())
        d.ctrl[w.ai]=np.clip(torque,-lim,lim)
        p.mj.mj_step(w.model,d)
        if j%40==39:rows.append(record(a))
    values=np.asarray(rows)
    require(not any(x.number for x in d.warning) and np.isfinite(values).all(),'solver')
    return values,clipped


def monitor(t,values,frames):
    q=values[:,[4,5,6,3]].copy()
    q/=np.linalg.norm(q,axis=1)[:,None]
    angle=np.degrees(yaw(q))
    obs=[]
    for r in frames:
        u=np.array([int(r['t0']),int(r['t1'])])
        require(u[0]>=t[0] and u[-1]<=t[-1],'end coverage')
        a,b=np.interp(u-t[0],t-t[0],angle)
        obs.append(b-a)
    return np.asarray(obs)


def task(job):
    inputs,o,dest,batch=job
    source=o/'原厂策略闭环/步态分解01/闭环'/(batch+'_sr9.npz')
    ref=o/'视觉/转向约束01'/batch/'逐侧.csv'
    rows=[r for r in read(ref) if r['phase']=='tail']
    require(len(rows)==4 and all(r['status']=='ok' for r in rows),'event windows')
    raw,y,lag,fp,actual,imu,_=p.read(inputs,batch)
    with np.load(source) as z, np.load(fp) as other:
        for k in other.files:require(np.array_equal(other[k],z[k]),'baseline '+k)
        z=dict(z)
    t=z['board']
    names=list(z['axis_names']);jn=list(z['joint_names'])
    require(np.array_equal(t,y['board']) and jn==list(raw['joint_names']),'state')
    require([a.split('_')[1] for a in names]==[v for v in ('hip','thigh','calf','foot') for _ in range(4)],'order')
    order=np.array([jn.index(a) for a in names])
    joint_order=np.argsort(order)
    groups=[]
    for e in sorted(set(r['event'] for r in rows)):
        pair=sorted([r for r in rows if r['event']==e],key=lambda r:r['camera'])
        require([r['camera'] for r in pair]==['video0','video2'],'streams')
        a=int(t.searchsorted(min(int(r['t0']) for r in pair),'right'))-1
        b=int(t.searchsorted(max(int(r['t1']) for r in pair)))
        for extra in PRE:groups.append((int(e),pair,a,b,extra,a-extra//20))
    engine=p.independent(p.policy_closed.bare(raw),t,lag,z['params'])
    tape,saved=capture(engine,z,{q[-1] for q in groups})
    values={};scores=[]
    for e,pair,a,b,extra,k in groups:
        ref_time=t[k:b+1]
        n=40*(b-k)
        at=ids(raw['target_board_ns'],int(t[k]),z['delay_ticks'][:,0].astype(np.int64),n)
        measured=raw['target'][:,order,:6][at,np.arange(16)]
        own=tape[k*40:b*40]
        key='e%d_p%d_'%(e,extra)
        values[key+'start']=ref_time
        values[key+'factory']=own
        values[key+'measured']=measured
        vis=np.array([float(r['angle']) for r in pair])
        gyro=np.array([float(r['imu']) for r in pair])
        for group in GROUPS:
            command=blend(own,measured,group)
            v,clipped=fork(engine,saved[k],command)
            if group=='sim':require(np.array_equal(v,z['sim'][k:b+1]),'reference')
            angles=monitor(ref_time,v,pair)
            if group=='sim':np.testing.assert_allclose(angles,[float(r['sr9']) for r in pair],atol=1.e-6)
            post=v[a-k:]
            dq=p.project(post,joint_order)-actual[a:b+1]
            frame=v[:,3:7]
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(frame[:,1]**2+frame[:,2]**2),-1,1)))
            values[key+group]=v
            scores.append(dict(batch=batch,event=e,lead_ms=extra,group=group,k=k,a=a,b=b,
               t0=int(ref_time[0]),t1=int(ref_time[-1]),steps=n,observed=gyro.mean(),camera=vis.mean(),
               camera0=angles[0],camera2=angles[1],yaw=angles.mean(),vis_mae=np.mean(abs(vis-angles)),
               imu_mae=np.mean(abs(gyro-angles)),leg_rmse=np.sqrt((dq[:,p.LEGS]**2).mean()),
               wheel_rmse=np.sqrt((dq[:,p.WHEELS]**2).mean()),switch_rad=max(abs(command[0,:12,0]-own[0,:12,0])),
               wheel_peak=abs(command[40*(a-k):,12:,1]).max(),wheel_ff=abs(command[40*(a-k):,12:,2]).max(),
               unstable=int(tilt.max()>45 or v[:,2].min()<.25),peak_tilt=tilt.max(),min_z=v[:,2].min(),clipped_ticks=clipped))
    out=dest/(batch+'.npz')
    with out.open('xb') as f:np.savez_compressed(f,**values)
    return scores,dict(batch=batch,trajectory=m.sha(source),original=m.sha(fp),events=m.sha(ref),sha256=m.sha(out))


def main(inputs,o,out):
    out.mkdir()
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(task,[(inputs,o,out,k) for k in ('D1','D2')]))
    scores=[r for s,_ in results for r in s]
    require(len(scores)==96,'coverage')
    csv_out(out/'互换.csv',scores)
    meta=dict(inputs=[v for _,v in results],groups=GROUPS,pre=PRE,program=m.sha(Path(__file__)),
        board=m.sha(inputs[1]),design=m.sha(gate.PLAN.with_name('tail.md')),index=m.sha(Path(__file__).with_name('drive_tape.py')))
    m.write(out/'输入.json',meta)
    for e in range(1,5):
        print(e,' '.join(r['group']+' %.3f'%r['yaw'] for r in scores if r['lead_ms']==0 and r['event']==e))
if __name__=='__main__':main(tuple(map(Path,sys.argv[1:-2])),*map(Path,sys.argv[-2:]))
