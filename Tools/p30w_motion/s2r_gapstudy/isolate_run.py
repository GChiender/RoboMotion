"""P30W D7 offline replay at the SR9 clock. Only MuJoCo state is modified."""
from pathlib import Path
import sys,json
from unittest.mock import patch
import numpy as np
from .motion_run import (MS,STEP,LAG,split,base,real,sim,predict,replay,held,sample,
                         require,output,sha,raw,roll,angles,mujoco)
from .isolate import AXES,replace,roster,pairs as pair_roster

PREVIOUS=real.ROOT/'unit_tests/task_p30w_s2r_gapstudy/motion'
HASH='7e8578787b20f95d3131482f4170fa45da89ae3ff6c1af6f7115627e902a101e'

def original():
    p=PREVIOUS/'SHA256SUMS'
    require(sha(p)==HASH and sha(raw.URDF)==raw.SHA,'previous or robot')
    for line in p.read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(real.ROOT/name)==h,name)
    return json.loads((PREVIOUS/'正式/来源.json').read_text()),{v['replace']:v for v in real.load_rows(PREVIOUS/'正式/拆分.csv')}

def seed():
    prior,reference=original()
    key,r,a,parts=split(None)
    require(tuple(a['names'])==AXES,'axes')
    p=base.order(r['joint_names'],AXES)
    t0=a['t'][0]
    mt=r['raw_target_send_ns']
    indexes=slice(*mt.searchsorted([t0-50*MS,t0+len(a['t'])*40*STEP-STEP+50*MS]))
    t=mt[indexes]
    tape=r['raw_target'][indexes][:,p]
    require(real.fingerprint(t,tape)==prior['nominal_sha'],'board tape')
    install=sim.prior.install
    opening=[]
    def capture(runner,*args):
        value=install(runner,*args)
        opening.append(runner.world.previous.copy())
        return value
    with patch.object(sim.prior,'install',capture):
        z,state,prev=predict(key,r,a,{0})
    old,=opening
    require(real.fingerprint(z['history'])==prior['states'] and real.fingerprint(z['mit'])==prior['policy']
            and prev==prior['seed_ns'] and prev<t0 and LAG.tolist()==prior['lag_ns'],'policy provenance')
    grid=t0+np.arange(4_000_000_000//STEP)*STEP
    recorded=held(t,tape[:,:,:6],grid,LAG)
    ctrl=held(np.r_[z['tick'][0]-10*MS,z['tick']],np.concatenate([old[None],z['mit']]),grid,LAG)
    diff=np.column_stack(np.where(ctrl[:,:12,1:]!=recorded[:,:12,1:]))
    require(len(diff)==12 and set(diff[:,1])==set(range(12)) and (diff[:,2]==4).all(),'limit events')
    require((state['world'].limit[:12]==150).all(),'leg limits')
    for step,axis,_ in diff:
        require(step==(691 if axis<4 else 683),'unexpected mismatch step')
        for observed,edge in ((ctrl,step),(recorded,step+1)):
            require((observed[:edge,axis,5]==150).all() and (observed[edge:,axis,5]==110).all(),'limit edge')
    np.testing.assert_array_equal(ctrl[:,:12,1:5],recorded[:,:12,1:5])
    np.testing.assert_array_equal(ctrl[:,:12,1:5],np.broadcast_to([0.,0.,80.,9.],ctrl[:,:12,1:5].shape))
    point=r['send_ns'].searchsorted(t0,'left')-1
    np.testing.assert_array_equal(r['q'][point,p[:12]],z['history'][0,10:22])
    return r,a,p,grid,state,ctrl,recorded,z['history'][:len(grid)],reference,parts[0][1]

def inputs(r,p,grid,state,ctrl,recorded,history):
    world=state['world']
    init=r['send_ns'].searchsorted(grid[0],'left')-1
    result=[]
    for j,name in enumerate(AXES[:12]):
        qref=world.model.qpos0[world.qi[j]]
        for label,left,right in [('prefix',0,200),('onset',200,400),('early',0,400),('all',0,4000)]:
            sl=slice(left*MS//STEP,right*MS//STEP)
            q=recorded[sl,j,0]
            actual=ctrl[sl,j,0]
            error=q-actual
            result.append(dict(axis=name,raw_column=p[j],scope=label,samples=len(q),kp=80,kd=9,limit_mit_min=recorded[sl,j,5].min(),limit_mit_max=recorded[sl,j,5].max(),
                limit_sr9_min=ctrl[sl,j,5].min(),limit_sr9_max=ctrl[sl,j,5].max(),
                sim_qpos0=qref,initial_feedback=r['q'][init,p[j]],initial_sim=history[0,10+j],
                initial_mit=recorded[0,j,0],initial_policy=ctrl[0,j,0],q_bias=error.mean(),
                q_rmse=real.rms(error),q_peak=np.max(abs(error)),mit_mean=q.mean(),sim_mean=actual.mean(),
                fixed_state_pd_rms=80*real.rms(error)))
    return result

def launch(dest):
    r,a,p,grid,state,ctrl,recorded,history,ref,on=seed()
    it=r['raw_imu_send_ns']
    jt=r['send_ns']
    i=slice(*it.searchsorted([grid[0],grid[-1]]))
    end=grid[0]+400*MS
    j=slice(*jt.searchsorted([grid[0],end]))
    n=(end-grid[0])//STEP
    require(np.max(np.diff(it[i]))<=10*MS and np.max(np.diff(jt[j]))<=4*MS and len(jt[j])==200,'support')
    verify=inputs(r,p,grid,state,ctrl,recorded,history)
    pairs,rows,details=[],[],[]
    limits=[]
    mismatch=np.column_stack(np.where(ctrl[:,:12,5]!=recorded[:,:12,5]))
    for name,indices in [*roster(a['names']),*pair_roster(a['names'])]:
        v=replace(ctrl,recorded,indices)
        x,torque=replay(state['world'],state[0],v)
        for step,axis in mismatch:
            orig=ctrl[step,axis,5]
            new=recorded[step,axis,5]
            require(orig==110 and new==150 and abs(torque[step,axis])<min(orig,new),'limit clipping')
            limits.append(dict(group=name,axis=AXES[axis],ms=(grid[step]-grid[0])/MS,old=orig,new=new,
                               torque=torque[step,axis],margin_Nm=min(orig,new)-abs(torque[step,axis])))
        if name=='native':
            np.testing.assert_array_equal(history,x)
            original=torque.copy()
        if name in ref:
            for k,value in [('control_sha',v),('state_sha',x)]:
                require(real.fingerprint(value)==ref[name][k],name+' '+k)
        np.testing.assert_array_equal(x[0],history[0])
        observed=sample(grid,x,it[i],STEP)
        tilt=roll.score.old.inclination(r['raw_imu'][i,6:10],observed[:,[4,5,6,3]])
        row=dict(group=name,axes=' '.join(AXES[k] for k in indices),count=len(indices),
                 peak_deg=max(tilt),minimum_z=x[:,2].min(),state_sha=real.fingerprint(x),control_sha=real.fingerprint(v))
        for th in (15,30,60):
            hit=np.flatnonzero(tilt>th)
            row['first%d_s'%th]=(it[i][hit[0]]-grid[0])/1e9 if len(hit) else None
            if name in ref:
                expected=ref[name]['first%d_s'%th]
                require((float(expected) if expected else None)==row['first%d_s'%th],'marker')
        hit=tilt>15
        sustained=np.flatnonzero(hit[:-2]&hit[1:-1]&hit[2:])
        row['confirmed15_s']=(it[i][sustained[0]+2]-grid[0])/1e9 if len(sustained) else None
        y=sample(grid,x,jt[j],STEP)
        err=np.c_[y[:,10:22]-r['q'][j][:,p[:12]],y[:,38:42]-r['dq'][j][:,p[12:]]]
        target=v[:n,:12,0]-ctrl[:n,:12,0]
        response=torque[:n,:12]-original[:n,:12]
        metrics=angles({},r,dict(history=x),grid,grid[0],end)
        row.update(first_imu=metrics['n'],first_joint=len(err),leg=real.rms(err[:,:12]),wheel=real.rms(err[:,12:]),
                   gyro=metrics['gyro'],tilt=metrics['tilt_deg'],yaw=metrics['yaw_deg'],
                   q_all=real.rms(target),q_selected=real.rms(target[:,indices]) if indices else None,
                   tau_all=real.rms(response),tau_selected=real.rms(response[:,indices]) if indices else None)
        rows.append(row)
        for k,axis in enumerate(AXES):
            details.append(dict(group=name,axis=axis,unit='rad' if k<12 else 'rad/s',
                substituted=k in indices,rmse=real.rms(err[:,k]),input_rms=real.rms(target[:,k]) if k<12 else None,
                tau_shift_rms=real.rms((torque-original)[:n,k])))
        for block in range(10):
            choose=(it[i]>=grid[0]+400*block*MS)&(it[i]<grid[0]+400*(block+1)*MS)
            pairs.append(dict(group=name,start_ms=block*400,peak_deg=max(tilt[choose]),
                              rms_deg=real.rms(tilt[choose]),n=choose.sum()))
        print(name,row['peak_deg'],row['first15_s'],flush=True)
    require(len(rows)==46 and len(details)==736,'coverage')
    receipt=dict(previous=HASH,device=raw.DEVICE,urdf=raw.SHA,mujoco=mujoco.__version__,numpy=np.__version__,
        start=int(grid[0]),se2_ns=int(on),dt_ns=int(STEP),policy_steps=len(a['t'])*40,branches=46,
        steps_per_branch=len(grid),independent=False,online=False)
    dest.mkdir(parents=True,exist_ok=False)
    for label,items in [('替换',rows),('坐标与输入',verify),('逐轴',details),('分段',pairs),('限幅',limits)]:
        output(dest,label,items)
    (dest/'来源.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    from .isolate_report import write
    write(dest,rows,verify,receipt,limits)

if __name__=='__main__':
    launch(Path(sys.argv[1]))
