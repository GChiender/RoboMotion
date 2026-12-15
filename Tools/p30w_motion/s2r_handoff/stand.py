"""P81 zero-body-command simulation only. No mission provider or robot interface."""
from pathlib import Path
import sys,csv,math
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from s2r_async import grade_stand as parent
from s2r_async import ground as g,ground_stress
from s2r_dispatch.audit import require,sha,csv_out,load

PLAN=g.ROOT/'unit_tests/task_p30w_s2r_handoff/stand/plan.md'
SURFACES=('F','D','DW','SDW','SIDE','LOW','SLIDE','SIDE02')
FRICTION={'LOW':.10,'SLIDE':.02,'SIDE02':.02}
BIAS={'p05':[.05]*4,'m05':[-.05]*4,'p30':[.30]*4,'m30':[-.30]*4,'p80':[.80]*4,
      'diff':[.4,-.4,.4,-.4],'fl':[.4,0,0,0]}
ORDER=['FL','FR','RL','RR']
N=6000
mj=g.mj


def jobs():
    return [(s,m,b) for s in SURFACES for m in ('sr9','fit1') for b in ('base','zero')]+[
        ('DW',m,b) for b in BIAS for m in ('sr9','fit1')]


def reference(q,b):
    require(np.shape(q)==(4,) and np.isfinite(q).all() and b in ('base','zero',*BIAS),'anchor')
    return np.asarray(q)+np.asarray(BIAS.get(b,[0.]*4))


def quiet(v):
    good=(v[:,0]<=.01)&(v[:,1]<=.05)
    fail=np.flatnonzero(~good)
    return bool(good.all()),bool(len(v)>=5001 and good[-5001:].all()),(
        .5*int(fail[0]+1) if len(fail) else None),(.5*int(fail[-1]+1) if len(fail) else None)


def heading(q):
    w,x,y,z=q.T
    return np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y))


def yaw_error(q,h):
    a=heading(q)-h
    return np.abs(np.rad2deg(np.arctan2(np.sin(a),np.cos(a))))


def side_quat(q):
    # Rotation about inclined floor normal. Positive yaw points toward world +y.
    result=np.empty(4)
    mj.mju_mulQuat(result,q,np.array([.5**.5,0,0,.5**.5]))
    return result


def force(w,p):
    # Contact forces reported by the last 0.5ms integration step of each 20ms period.
    values=np.zeros((4,3));f=np.empty(6)
    for j,c in enumerate(w.data.contact):
        l,r=sorted(c.geom)
        if l==0 and r in p.ids:
            mj.mj_contactForce(w.model,w.data,j,f)
            values[p.ids.index(r)]+=f[:3]
    return np.c_[values[:,0],np.hypot(values[:,1],values[:,2])][[0,2,1,3]]


def prepare(stack,surface,model):
    tag=surface if surface in ('F','D','DW','SDW') else 'DW'
    if tag=='SDW':stack.enter_context(ground_stress.experiment())
    stack.enter_context(patch.dict(g.sim.gc.EXTRA,g.SURF))
    stack.enter_context(patch.object(g.hold_plant,'mu',g.mu))
    stack.enter_context(patch.object(g.grade,'mu',g.mu))
    stack.enter_context(patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp))
    w,p=g.sim.setup(g.rooms()['P81'],tag,model)
    g.physical(w,p,tag,model)
    require([name[:2] for name in w.actor.driver.walk.names[-4:]]==ORDER and
        [w.model.geom(i).name[:2] for i in p.ids]==['FL','RL','FR','RR'],'order')
    if surface in ('SIDE','SIDE02'):
        q=w.data.qpos
        q[3:7]=side_quat(q[3:7])
        mj.mj_forward(w.model,w.data)
        require(abs(heading(q[3:7])-math.pi/2)<1.e-10,'inclined orientation')
        np.testing.assert_allclose(w.data.xmat[w.model.body('base_link').id].reshape(3,3)[:,2],p.n,atol=1.e-10)
    return w,p


def rolling(a):
    return np.asarray(a).reshape(-1,40).max(axis=1)


def first(a,test):
    where=np.flatnonzero(a>test)
    return .5*int(where[0]+1) if len(where) else None


def worker(job):
    out,old,s,model,b=job
    with ExitStack() as stack:
        w,p=prepare(stack,s,model)
        cmd=np.zeros(3);q,v=w.data.qpos,w.data.qvel
        for _ in range(160):
            _,hit=p.step(w,cmd)
            require(not hit and not hasattr(p,'issue'),'warm up')
        initial=np.r_[q[:7],v[:6],q[w.qi],v[w.vi]]
        raw=w.aged[2][-4:].copy()
        ref=reference(raw,b)
        factory=w.actor.step
        mode='base' if b=='base' else 'elastic'
        w.actor.step=lambda *a:parent.stand(factory(*a),ref,mode)
        if s in FRICTION:
            require(p.band,'low friction')
            w.model.geom_friction[0,0]=FRICTION[s]
            stack.enter_context(patch.object(g.hold_plant,'mu',lambda x:FRICTION[s]))
        physical=np.empty((40*N,17));j=0
        step=mj.mj_step
        idx=np.asarray(w.ai[-4:])
        def collect(m,d):
            nonlocal j
            step(m,d)
            physical[j,:7]=q[:7]
            physical[j,7:13]=v[:6]
            physical[j,13:]=d.ctrl[idx]
            j+=1
        stack.enter_context(patch.object(mj,'mj_step',collect))
        forces=[];state=[];mit=[];reason='complete'
        for _ in range(N):
            u,hit=p.step(w,cmd)
            state.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            mit.append(u)
            forces.append(force(w,p))
            if hit:reason='collision'
            elif q[2]<.25 or 2*(q[4]**2+q[5]**2)>1-math.cos(math.pi/4):reason='unstable'
            elif math.hypot(q[0]-initial[0],q[1]-initial[1])>1.5:reason='excursion'
            if reason!='complete':break
        n=len(state)
        data=physical[:j]
        require(j==40*n and np.isfinite(data).all() and n==len(p.mu)-160,'frames')
        state=np.array(state);mit=np.array(mit)
        np.testing.assert_array_equal(state[:,:13],data[39::40,:13])
        mat=np.array(p.mu[160:])[:,[0,2,1,3]]
        if s in FRICTION:require((mat[mat>0]==FRICTION[s]).all(),'effective friction')
        peak=np.asarray(p.effort[160:])
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(data[:,4:6]**2,axis=1),-1,1)))
        xy=np.linalg.norm(data[:,:2]-initial[:2],axis=1)*1000
        angle=yaw_error(data[:,3:7],heading(initial[3:7]))
        vel=np.c_[np.hypot(*data[:,7:9].T),np.linalg.norm(data[:,10:13],axis=1)]
        speed,omega=vel.T
        continuous,final,early,last=quiet(vel)
        effort=np.abs(data[:,13:]).reshape(-1,40,4).max(axis=1)
        over=sum(int(t) for t in peak[:,2])
        clean=reason=='complete' and not hasattr(p,'issue') and not over and tilt.max()<=45
        location=bool(xy.max()<=80 and angle.max()<=5)
        passed=bool(clean and location and final)
        prior=''
        if s in ('F','D','DW','SDW') and b in ('base','zero'):
            path=old/f'{s}_{model}_{mode}.npz'
            with np.load(path) as z:
                np.testing.assert_array_equal(state[:1500],z['plant'])
                np.testing.assert_array_equal(mit[:1500],z['mit'])
                np.testing.assert_array_equal(z['reference'],raw)
            prior=sha(path)
        file=out/f'{s}_{model}_{b}.npz'
        motion=np.column_stack([rolling(x) for x in (xy,angle,tilt,speed,omega)])
        with file.open('xb') as fp:
            np.savez_compressed(fp,plant=state,mit=mit,command=cmd,initial=initial,raw=raw,ref=ref,
                plane_normal=p.n,plane_origin=p.origin,axis=w.actor.driver.walk.names,material=mat,
                contact=forces,torque=effort,requested=peak[:,0],over=peak[:,2],motion=motion,
                fields=['max_mm','max_yaw_deg','max_tilt_deg','max_xy_m_s','max_xyz_rad_s'],
                start=data[:2000],tail=data[-5001:])
        load=np.asarray(forces)
        def at(seconds):return float(xy[seconds*2000-1]) if j>=seconds*2000 else None
        result=dict(surface=s,model=model,mode=b,reason=reason,end_ms=n*20,prior=prior,sha=sha(file),
            d8=at(8),d30=at(30),d60=at(60),d120=at(120),peak_mm=float(xy.max()),
            dx_mm=(q[0]-initial[0])*1000,dy_mm=(q[1]-initial[1])*1000,
            last10_mm=np.linalg.norm(q[:2]-data[-20001,:2])*1000 if j>20000 else None,
            mean_roll_mm=np.mean(q[w.qi[-4:]]-initial[25:29])*108,
            yaw_deg=angle.max(),tilt_deg=tilt.max(),peak_mm_s=speed.max()*1000,peak_xyz=omega.max(),
            last_mm_s=max(speed[-5001:])*1000,last_xyz=max(omega[-5001:]),
            first80_ms=first(xy,80),first5deg_ms=first(angle,5),first_fast_ms=early,last_fast_ms=last,
            max_req_nm=peak[:,0].max(),peak_nm=effort.max(),over60=over,max_normal_n=load[:,:,0].max(),
            max_tangent_n=load[:,:,1].max(),lost_contact_samples=int((mat==0).any(axis=1).sum()),
            issue=getattr(p,'issue',''),location=int(location),quiet_tail=int(final),
            tail_hold=int(passed),continuous=int(passed and continuous))
        print('STAND',s,model,b,reason,n,round(xy.max(),3),int(passed),flush=True)
        return result


def pinned(old):
    files=[Path(x.__file__) for x in [parent,g,ground_stress,g.hold_plant,g.grade,g.sim,g.sim.gt,
                                       g.d.ramp,sys.modules[__name__]]]+[PLAN]
    return dict(jobs=jobs(),order=ORDER,n=N,prior=sha(old/'静立.csv'),mu=FRICTION,bias=BIAS,
        sources={str(f.relative_to(g.ROOT)):sha(f) for f in files},numpy=np.__version__,mujoco=mj.__version__)


def main(stage,old,out):
    g.d.offline()
    if stage=='freeze':
        out.mkdir()
        g.sim.write(out/'预设.json',pinned(old))
        return
    require(stage=='run' and load(out/'预设.json')==dict(pinned(old),jobs=[list(x) for x in jobs()]),'frozen')
    with g.ProcessPoolExecutor(4) as pool:rows=list(pool.map(worker,[(out,old,*j) for j in jobs()]))
    csv_out(out/'试次.csv',rows)


if __name__=='__main__':main(sys.argv[1],*map(Path,sys.argv[2:]))
