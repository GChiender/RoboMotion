"""Read-only diagnostics in the solver frame, paired with the same pre-step velocity."""
from copy import copy
import numpy as np
import mujoco as mj
from s2r_coast.load_contact import points,jac
from s2r_isolation.state_run import MS,STEP,AXES,replay,require
from .slip import estimate,directions,weighted


def hypotheses(w,ids,d):
    require(not d.qvel[:3].any(),'nonzero prior')
    # Match the old estimator at z=0. Rigid translation of the full assembly
    # does not affect the point Jacobian. Placement on the plane follows.
    m=w.model
    z=copy(d)
    z.qpos[2]=0
    mj.mj_forward(m,z)
    mid,edge=points(m,z,ids)
    axis=z.geom_xmat[ids][:,[2,5,8]]
    forward=z.xmat[m.body('base_link').id][[0,3,6]]
    a=jac(m,z,ids,mid)@z.qvel
    b=jac(m,z,ids,edge)@z.qvel
    require(np.max(abs(jac(m,d,ids,points(m,d,ids)[1])@d.qvel-b))<1.e-10,'height dependence')
    solutions,diag,speed=estimate(forward,axis,a,b,edge[:,2])
    h=forward.copy()
    h[2]=0.
    h/=np.linalg.norm(h)
    left=np.array([-h[1],h[0],0.])
    t=directions(axis)
    t*=np.sign(t@h)[:,None]
    gap=edge[:,2]-min(edge[:,2])
    wheels=[]
    initial={}
    for mode,v in solutions.items():
        forward_residual=((v+b)*t).sum(axis=1)
        left_residual=(v[1]+b[:,1])*t[:,0]-(v[0]+b[:,0])*t[:,1]
        residual=np.hypot(forward_residual,left_residual)
        require(max(residual)+1.e-12>=diag['bound'],'contradiction bound')
        initial[mode]=dict(vx=v[0],vy=v[1],vz=v[2],front=v@h,left=v@left,
                           max_residual=max(residual),rms_residual=np.sqrt(np.mean(residual**2)))
        for j,k in enumerate(AXES[12:]):
            wheels.append(dict(mode=mode,axis=k,gap_mm=gap[j]*1000,predicted=speed[j],roll=forward_residual[j],
                       side=left_residual[j],vertical=(v+b[j])[2],roll_x=t[j,0],roll_y=t[j,1],
                       raw_x=b[j,0],raw_y=b[j,1],raw_z=b[j,2],mid_x=a[j,0],mid_y=a[j,1],mid_z=a[j,2]))
    return solutions,initial,dict(**diag,hx=h[0],hy=h[1]),wheels


def trace(w,ids,d,tape):
    m=w.model
    require(m.opt.integrator==0 and m.geom_type[0]==mj.mjtGeom.mjGEOM_PLANE,'Euler plane')
    lut={int(k):n for n,k in enumerate(ids)}
    wrench=np.zeros(6)
    J=np.zeros((3,m.nv))
    # mujoco.mj_step leaves contact kinematics at the instant preceding
    # integration. Preserve that qvel, then verify using constraint velocities.
    previous=d.qvel.copy()
    samples=[]
    errors=np.zeros((len(tape),2))
    def observe(i,state):
        total=0.
        for j,c in enumerate(state.contact):
            a,b=c.geom
            if c.efc_address<0 or (a!=0 and b!=0):continue
            floor_first=a==0
            sign=1 if floor_first else -1
            g=b if floor_first else a
            require(g in lut and c.dim>=3,'wheel and plane')
            f=c.frame.reshape(3,3)
            mj.mj_contactForce(m,state,j,wrench)
            force=sign*(wrench[:3]@f[:,2])
            total+=force
            require(force>=-1.e-9,'upward')
            if force<=0:continue
            mj.mj_jac(m,state,J,None,c.pos,m.geom_bodyid[g])
            vel=J@previous
            local=sign*(f@vel)
            q=c.efc_address
            raw=state.efc_vel[q:q+4]
            if m.opt.cone==0:
                expected=np.array([(raw[0]+raw[1])/2,(raw[0]-raw[1])/(2*c.friction[0]),
                                   (raw[2]-raw[3])/(2*c.friction[1])])
            else:expected=raw[:3]
            errors[i,0]=max(errors[i,0],np.max(abs(local-expected)))
            gx=state.geom_xmat[g]
            # Unit tangent on the horizontal ground, normal to the axle.
            length=np.hypot(gx[5],gx[2])
            require(length>1.e-6,'vertical wheel')
            rolling=(gx[5]*vel[0]-gx[2]*vel[1])/length
            lateral=(gx[2]*vel[0]+gx[5]*vel[1])/length
            samples.append((i,lut[g],force,rolling,lateral))
        errors[i,1]=abs(total-state.qfrc_constraint[2])
        previous[:]=state.qvel
    x,tau=replay(w,d,tape,observe)
    diff,load=errors.max(axis=0)
    require(diff<1.e-8 and load<1.e-7,'solver time '+str((diff,load)))
    return x,tau,np.asarray(samples),diff,load


def windows(tag,samples,grid,hold):
    index,axis,force,rolling,side=samples.T
    stamp=grid[index.astype(int)]
    for lo in range(0,400,100):
        bound=(stamp>=hold+lo*MS)&(stamp<hold+(lo+100)*MS)
        for j,k in enumerate(AXES[12:]):
            mask=bound&(axis==j)
            weights=force[mask]
            r=rolling[mask]
            v=side[mask]
            yield dict(**tag,axis=k,lo_ms=lo,hi_ms=lo+100,n=len(r),loaded_ms=len(set(index[mask]))*STEP/MS,
                       mean_N=weights.sum()*STEP/(100*MS),roll=weighted(weights,r),side=weighted(weights,v),
                       tangent=weighted(weights,np.hypot(r,v)))
