"""Read-only pre-step observations and offline matched interventions in the original SR9 plant."""
from copy import copy
import numpy as np
import mujoco as mj
from s2r_interleave.switch import yaw_rate
from s2r_isolation.state_run import STEP,MS,replay
from .brake import require,kick,rates

def body(m,d):
    root=m.body('base_link').id
    require(root==1,'visible root')
    # A_z times free-root and all joint velocities gives Lz about the moving COM.
    A=np.empty((3,m.nv))
    mj.mj_angmomMat(m,d,A,root)
    g=d.xmat[root].reshape(3,3)[2].copy()
    k=A[2]
    require(np.abs(k[:3]).max()<1.e-10,'unwanted linear momentum')
    H=k@d.qvel
    mj.mj_subtreeVel(m,d)
    require(abs(H-d.subtree_angmom[root,2])<1.e-9,'momentum cross-check')
    return g,k,H


def matrix(w,q,gyro,joint,speed):
    """Sequence of Izz, Lz, non-yaw rigid rotation and relative motion of legs and wheels."""
    m=w.model
    d=mj.MjData(m)
    rate=yaw_rate(q,gyro)
    require(joint.shape==speed.shape==(len(q),16) and np.isfinite(joint).all() and
            np.isfinite(speed).all() and np.max(abs(np.linalg.norm(q,axis=1)-1))<.02,'sensors')
    out=np.empty((len(q),5))
    for i in range(len(q)):
        d.qpos[3:7]=q[i,[3,0,1,2]]/np.linalg.norm(q[i])
        d.qpos[w.qi]=joint[i]
        d.qvel[3:6]=gyro[i]
        d.qvel[w.vi]=speed[i]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        g,k,H=body(m,d)
        I=k[3:6]@g
        rel=k[w.vi]*speed[i]
        out[i]=I,H,k[3:6]@(gyro[i]-g*rate[i]),rel[:12].sum(),rel[12:].sum()
    require(np.all(out[:,0]>0) and np.abs(rates(out)-rate).max()<1.e-10,'rate identity')
    return out


def estimated(w,imu,joint):
    return matrix(w,imu[:,6:],imu[:,3:6],joint[:,:,0],joint[:,:,1])


def predicted(w,v):
    return matrix(w,v[:,[4,5,6,3]],v[:,7:10],v[:,10:26],v[:,26:42])


def simulate(w,ids,origin,tape,at,goal,sign):
    """Change total vertical angular momentum once. Joint feedback is never replayed into the PD."""
    require(0<at<len(tape) and sign in (-1,0,1) and np.isfinite(goal),'bad intervention')
    m=w.model
    lut={int(k):i for i,k in enumerate(ids)}
    contact=np.zeros((len(tape),4))
    stats={}
    wrench=np.empty(6)
    def observe(i,d):
        # Euler contact outputs and COM are both pre-step. d.qvel is post-integration.
        for j,c in enumerate(d.contact):
            if c.efc_address<0:continue
            a,b=c.geom
            if a!=0 and b!=0:continue
            g=b if a==0 else a
            require(g in lut,'contact not on wheel')
            mj.mj_contactForce(m,d,j,wrench)
            f=(1 if a==0 else -1)*(wrench.reshape(2,3)@c.frame.reshape(3,3))
            x,y,_=c.pos-d.subtree_com[1]
            contact[i,lut[g]]+=x*f[0,1]-y*f[0,0]+f[1,2]
        if i+1==at:
            z=copy(d)
            mj.mj_forward(m,z)
            g,k,initial=body(m,z)
            jac=np.empty((3,m.nv))
            mj.mj_jacSubtreeCom(m,z,jac,1)
            impulse=sign*(goal-initial)
            delta=kick(g,k,jac,impulse)
            v0=z.subtree_linvel[1].copy()
            if sign:
                d.qvel[:6]+=delta[:6]
            require(np.array_equal(d.qvel[6:],z.qvel[6:]) and np.array_equal(d.qpos,z.qpos),'joint injection')
            z.qvel[:]=d.qvel
            mj.mj_forward(m,z)
            H=body(m,z)[2]
            speed_error=np.linalg.norm(v0-z.subtree_linvel[1])
            require(abs(H-initial-impulse)<1e-9 and speed_error<1e-9,'unmatched correction')
            stats.update(pre=initial,goal=goal,post=H,impulse=impulse,spin=g@delta[3:6],
                         delta_base=np.linalg.norm(delta[:3]),com_error=speed_error)
    x,tau=replay(w,origin,tape,observe)
    require(len(stats)>0,'missed correction')
    impulses=np.vstack((np.zeros(4),np.cumsum(contact*STEP*1.e-9,axis=0)))
    return x,tau,impulses,stats


def at_joint(t,jt,j,how):
    before=jt.searchsorted(t,'right')-1
    after=jt.searchsorted(t)
    require(before.min()>=0 and after.max()<len(j) and
            np.max(jt[after]-jt[before])<=4*MS,'joint bracket')
    if how=='last':return j[before]
    if how=='next':return j[after]
    require(how=='interp','state alignment')
    w=((t-jt[before])/np.maximum(1,jt[after]-jt[before]))[:,None,None]
    return (1.-w)*j[before]+w*j[after]
