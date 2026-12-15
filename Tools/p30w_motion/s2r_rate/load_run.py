"""Fore/aft COM perturbation with immutable real and recomputed simulated MIT targets."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
import mujoco as mj

from s2r_support.plant import (source,PROBES,real,sha,base,sim,MS,STEP,AXES,predict,
        require,sample,pose,angles,raw)
from s2r_support.short import coverage,counter,axis_rmse
from s2r_gapstudy.motion_run import LAG,held,output,replay
from s2r_pivot.grip_stream import verify_model
from . import load_static
from .load import shifted,OFFSETS,rear_share,better,pitch

PRIOR=real.ROOT/'unit_tests/task_p30w_s2r_support'
PIN='f66334c9e4e2bc8406cfa93620188ce1fa7e18a532307b762eb718f65e75b795'
HERE=PRIOR.parent/'task_p30w_s2r_rate/load'
WINDOWS=(400,1000,2000,4000)

def check():
    f=PRIOR/'SHA256SUMS'
    require(sha(f)==PIN and sha(raw.URDF)==raw.SHA,'source mismatch')
    for line in f.read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(real.ROOT/name)==h,name)
    require(STEP==500000 and np.array_equal(LAG,np.repeat([4*MS,0],[4,12])),'schedule')
    return {k.name:sha(k) for k in [HERE/'plan.md',*sorted(Path(__file__).parent.glob('load*.py'))]}

def window(key):
    r,full=source(key)
    a=dict(full,t=full['t'][:200])
    require(tuple(a['names'])==AXES and len(a['t'])==200,'axis map')
    p=base.order(r['joint_names'],AXES)
    on=a['t'][0]
    end=on+4000*MS
    grid=np.arange(on,end,STEP,dtype=np.int64)
    jt,it,mt=[r[name] for name in ('send_ns','raw_imu_send_ns','raw_target_send_ns')]
    j=coverage(jt,on,end,4*MS)
    i=coverage(it,on,end,10*MS)
    h=coverage(mt,on-max(LAG),end,4*MS)
    h=slice(h.start-1,h.stop)
    u=r['raw_target'][h][:,p]
    require(counter(u) and not u[:,12:,3].any(),'MIT publication')
    tape=held(mt[h],u[:,:,:6],grid,LAG)
    real_axes=np.c_[r['q'][j][:,p[:12]],r['dq'][j][:,p[12:]]]
    info=dict(clip=key,start_ns=int(on),end_ns=int(end),imu=len(it[i]),joint=len(jt[j]),targets=len(mt[h]),
        imu_max_gap_ns=int(np.diff(it[i]).max()),joint_max_gap_ns=int(np.diff(jt[j]).max()),
        mit_max_gap_ns=int(np.diff(mt[h]).max()),source_sha=real.fingerprint(jt[j],real_axes,it[i],r['raw_imu'][i]),
        published_sha=real.fingerprint(mt[h],u),applied_sha=real.fingerprint(tape))
    return r,a,grid,jt[j],real_axes,it[i],r['raw_imu'][i],tape,info

def contact(state,u):
    world=state['world']
    m=world.model
    ids=verify_model(m,AXES)
    require(m.opt.integrator==0 and m.opt.timestep==.0005 and (m.geom_friction[ids,0]==.7).all(),'integrator')
    lut=np.full(m.ngeom,4)
    lut[ids]=np.arange(4)
    forces=np.zeros((len(u),5))
    err=np.empty(len(u))
    f=np.empty(6)
    def step(k,d):
        for n,c in enumerate(d.contact):
            ground,g=c.geom
            if c.efc_address<0 or ground!=0:continue
            mj.mj_contactForce(m,d,n,f)
            forces[k,lut[g]]+=f[:3]@c.frame.reshape(3,3)[:,2]
        err[k]=forces[k].sum()-d.qfrc_constraint[2]
    x,tau=replay(world,state[0],u,step)
    require(np.max(abs(err))<1.e-8 and forces.min()>=0,'ground force')
    return x,forces,tau,np.max(abs(err))

def score(tag,data,x,f):
    r,_,grid,jt,actual,it,imu,_,_=data
    qv=sample(grid,x,jt,STEP)
    err=np.c_[qv[:,10:22],qv[:,38:42]]-actual
    sim_imu=sample(grid,x,it,STEP)
    observed,estimated,tilt=pose(it,imu,sim_imu)
    rel_pitch=pitch(sim_imu[:,[4,5,6,3]])-pitch(imu[:,6:10])
    bins=[]
    for start in range(0,4000,100):
        lo=grid[0]+start*MS
        hi=lo+100*MS
        active=(grid>=lo)&(grid<hi)
        t=(it>=lo)&(it<hi)
        j=(jt>=lo)&(jt<hi)
        bins.append(dict(**tag,start_ms=start,end_ms=start+100,joints=j.sum(),imu=t.sum(),
             rear_share=rear_share(f[active,:4]),peak=max(tilt[t]),tilt_deg=real.rms(tilt[t]),
             pitch_bias_deg=rel_pitch[t].mean(),yaw_bias_deg=(estimated-observed)[t].mean(),
             rear=real.rms(err[j,14:]),leg=real.rms(err[j,:12]),gyro=real.rms(sim_imu[t,7:10]-imu[t,3:6])))
    hit=np.flatnonzero(tilt>15.)
    first=(it[hit[0]]-grid[0])/MS if len(hit) else None
    o=np.flatnonzero(f[:,4]>1.)
    other=o[0]*STEP/MS if len(o) else None
    stats,axis=[],[]
    for ms in WINDOWS:
        end=grid[0]+ms*MS
        e=err[jt<end]
        angleset=angles(dict(**tag,ms=ms),r,dict(history=x),grid,grid[0],end)
        peak=max(tilt[it<end])
        load=f[grid<end,:4]
        worst=axis_rmse(e)
        diag=(load>10)
        off=(~diag[:,2:]).all(1)
        angleset.update(peak=peak,joint=len(e),leg=real.rms(e[:,:12]),wheel=real.rms(e[:,12:]),
            rear=real.rms(e[:,14:]),rear_share=rear_share(load),rear_low_ms=off.sum()*STEP/MS,
            nonwheel_N=f[grid<end,4].max(),worst_leg=worst[:12].max(),worst_wheel=worst[12:].max(),
            **{a[:2]+'_N':v for a,v in zip(AXES[12:],load.mean(axis=0),strict=True)})
        stats.append(angleset)
        for n,k in enumerate(AXES):
            axis.append(dict(**tag,ms=ms,axis=k,unit='rad' if n<12 else 'rad/s',rmse=worst[n],bias=e[:,n].mean(),peak_abs=abs(e[:,n]).max()))
    return stats,axis,first,other,bins

def trial(key):
    data=window(key)
    r,a,grid,_,_,_,_,recorded,meta=data
    ref,=[q for q in real.load_rows(PRIOR/'main/信号/试验.csv') if q['mask']=='0' and q['clip']==key]
    previous={q['case']:q for q in real.load_rows(PRIOR/'contact/正式/摘要.csv')}
    runs,stats,axes=[],[],[]
    static=[]
    blocks=[]
    for mm in OFFSETS:
        initial=[]
        original=sim.prior.install
        with ExitStack() as stack:
            def install(runner,*args):
                value=original(runner,*args)
                model=runner.world.model
                dx=stack.enter_context(shifted(model,mm))
                initial.append((dx,runner.world.previous.copy()))
                return value
            with patch.object(sim.prior,'install',install):
                z,state,seed=predict('D1' if key.startswith('D') else key,r,a,{0})
            (dx,old),=initial
            m=state['world'].model
            body=m.body('base_link')
            x0=z['history'][0]
            require(int(ref['cutoff_ns'])==seed<grid[0],'prehistory')
            require(np.isclose(body.ipos[0],.0000621+mm*.001,rtol=0,atol=1.e-12),'COM')
            # Verify world COM projection in the rotating body frame at the same initial pose.
            d=mj.MjData(m)
            d.qpos[:]=state[0].qpos
            mj.mj_forward(m,d)
            R=d.xmat[body.id].reshape(3,3)
            ctr=R.T@(d.subtree_com[0]-d.xpos[body.id])
            ctrl=held(np.r_[z['tick'][0]-10*MS,z['tick']],np.concatenate([old[None],z['mit']]),grid,LAG)
            if not mm:
                quiet=load_static.quiet(key,data,state["world"])
                locked=ctrl.copy()
                orig=x0.copy()
                centre=ctr.copy()
                require(real.fingerprint(z['history'])==ref['history'] and real.fingerprint(z['mit'])==ref['control'],'policy')
                meta.update(seed_ns=seed,initial_sha=real.fingerprint(orig),policy_sha=ref['control'],
                    base_mass=float(body.mass[0]),total_mass=float(m.body_mass.sum()),base_ipos_m=body.ipos.tolist(),
                    inertia=body.inertia.tolist(),cmd_sha=real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd']))
                require(meta['cmd_sha']==ref['command'],'route')
            static+=load_static.evaluate(key,state["world"],quiet,mm)
            np.testing.assert_array_equal(x0,orig)
            np.testing.assert_allclose(1000*(ctr-centre),[dx,0,0],atol=1.e-10,rtol=0.)
            for name,u in [('measured',recorded),('policy',ctrl),('locked',locked)]:
                if not mm and name=='locked':continue
                x,f,tau,check_err=contact(state,u)
                np.testing.assert_array_equal(x[0],orig)
                if name=='policy':np.testing.assert_array_equal(x,z['history'])
                tag=dict(clip=key,mode=name,offset_mm=mm,whole_mm=dx)
                rows,details,first,other,bins=score(tag,data,x,f)
                blocks+=bins
                stats+=rows
                axes+=details
                digest=real.fingerprint(x)
                applied=real.fingerprint(u)
                if key=='D7' and not mm:
                    pin=previous['both' if name=='measured' else 'native']
                    require(pin['state']==digest and pin['control']==applied,'D7 baseline')
                runs.append(dict(**tag,state_sha=digest,control_sha=applied,force_sha=real.fingerprint(f),
                    torque_sha=real.fingerprint(tau),first15_ms=first,other_ms=other,z_residual_N=check_err,
                    steps=len(x),policy_change=real.rms(u[:,:12,0]-locked[:,:12,0]),wheel_change=real.rms(u[:,12:,1]-locked[:,12:,1])))
                print(key,name,mm,round(rows[2]['tilt_deg'],3),first,flush=True)
    return runs,stats,axes,meta,static,blocks

def generate(dest):
    require(not dest.exists(),'new output directory required')
    inputs=check()
    with ProcessPoolExecutor(3) as pool:
        result=list(pool.map(trial,PROBES))
    runs,stats,axes=([q for v in result for q in v[i]] for i in range(3))
    static=[row for v in result for row in v[4]]
    load_static.rank(static)
    blocks=[row for v in result for row in v[5]]
    require(len(blocks)==3120,"block coverage")
    rows={(v['clip'],v['mode'],v['offset_mm'],v['ms']):v for v in stats}
    require(len(rows)==len(stats)==312 and len(runs)==78 and len(axes)==len(stats)*16,'coverage')
    for r in stats:
        base=rows[(r['clip'],'policy' if r['mode']=='locked' else r['mode'],0,r['ms'])]
        r['better']=better(base,r)
    meta=dict(urdf=raw.SHA,device=raw.DEVICE,prior_sha=PIN,mujoco=mj.__version__,numpy=np.__version__,src=inputs,
        clips=[v[3] for v in result],step_ns=STEP,lag_ns=LAG.tolist(),independent=False,device_control=False)
    dest.mkdir()
    for label,items in [('试验',runs),('分窗',stats),('逐轴',axes),('静力',static),('百毫秒',blocks)]:
        output(dest,label,items)
    (dest/'来源.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    from .load_report import report
    report(dest,runs,stats,axes,static)

if __name__=='__main__':generate(Path(sys.argv[1]))
