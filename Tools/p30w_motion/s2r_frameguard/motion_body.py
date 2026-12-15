"""Install one in-memory base_link inertia before SR9 starts, retaining all seed fields."""
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_crossdepth.phase_run import Monitor,solve,require,real
from .motion import stretch

URDF=np.array([[.1719841,.0000134,-.0028718],[.0000134,.7258242,-.0031531],[-.0028718,-.0031531,.7710069]])

def tensor(m,b):
    r=np.zeros(9)
    mj.mju_quat2Mat(r,m.body_iquat[b])
    r=r.reshape(3,3)
    return (r*m.body_inertia[b])@r.T

def install(m,pct,mode):
    b=m.body('base_link').id
    ref=tensor(m,b)
    require(abs(m.body_mass[b]-21.7493209)<1e-9 and abs(m.body_mass.sum()-57.2697625)<1e-9,'trunk')
    np.testing.assert_allclose(ref,URDF,rtol=0,atol=5e-10)
    saved=[m.body_mass,m.body_ipos,m.geom_size,m.geom_friction,m.dof_armature,m.dof_damping,
           m.actuator_gainprm,m.actuator_ctrlrange,m.qpos0,m.body_pos]
    before=real.fingerprint(*saved)
    if mode!='native':
        target=stretch(ref,pct,mode)
        eig,axes=np.linalg.eigh(target)
        axes=axes[:,::-1].copy()
        if np.linalg.det(axes)<0:axes[:,-1]*=-1.
        mj.mju_mat2Quat(m.body_iquat[b],axes.ravel())
        m.body_inertia[b]=eig[::-1]
        mj.mj_setConst(m,mj.MjData(m))
    else:
        require(pct==0,'native polarity')
        target=ref
    new=tensor(m,b)
    np.testing.assert_allclose(new,target,atol=1e-12,rtol=0)
    require(real.fingerprint(*saved)==before,'non-intervention fields')
    return dict(mass=float(m.body_mass[b]),total=float(m.body_mass.sum()),protected=before,
         radial_mm=1e3*np.sqrt(new[2,2]/m.body_mass[b]),**dict(zip(('xx','xy','xz','yy','yz','zz'),new[np.triu_indices(3)])))

def integrate(key,r,a,pct,mode):
    setup=Monitor.setup
    logs=[]
    def prepare(self,runner,*args):
        logs.append(install(runner.world.model,pct,mode))
        return setup(self,runner,*args)
    with patch.object(Monitor,'setup',prepare):
        z,seed,grid,receipt,_,_=solve(key,r,a,0.)
    record,=logs
    receipt.update(record)
    receipt.update(seed_state=real.fingerprint(z['history'][0]),shaped=real.fingerprint(z['shaped']),
            mit_time=real.fingerprint(z['tick']),minimum_z=float(z['history'][:,2].min()))
    return z,seed,grid,receipt
