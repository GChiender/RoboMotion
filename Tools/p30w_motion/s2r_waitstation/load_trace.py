"""Instrument frozen SR9 and decay simulations, deriving contact work from point Jacobians."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
import mujoco as mj
from s2r_wheelhold import roll,decay
from s2r_wheelhold.roll import real,lat,require,sha,sim,WHEELS,HERE
from s2r_wheelhold.parameters import LEFT,RIGHT
from .load_math import tilt,project,roll_moment
LATERAL=LEFT+RIGHT
TURNS=('D12','C184')
DYN='C05_v100'
TRIALS={'SR9':0.,DYN:0.,'plus':.25,'minus':-.25,'leftLoad':0.,'rightLoad':0.}
BATCH=[(k,p) for k in TURNS+LATERAL for p in TRIALS if k in LATERAL or p in ('SR9',DYN)]
BASE=HERE.parent.parent/'task_p30w_s2r_waitstation/load'
PIN='12c450fd4f92afb5eab23d6cb8b108f2051c5f491f0d980b918cec52952e552f'

class Observe(roll.Monitor):
    def setup(self,r,p,branch):
        result=super().setup(r,p,branch)
        m=r.world.model
        g=sim.verify_model(m,p['names'])
        self.index={int(x):j for j,x in enumerate(g)}
        self.joints=m.dof_jntid[self.ids]
        self.bodies=m.geom_bodyid[g]
        require(np.array_equal(m.jnt_bodyid[self.joints],self.bodies) and m.opt.integrator==0,'model')
        self.jac=np.empty((3,m.nv))
        self.force=np.empty(6)
        self.rows=[]
        self.tau=np.zeros((len(self.log),4))
        require(m.jnt_type[0]==0 and not r.data.xfrc_applied.any(),'free root')
        self.root=m.jnt_bodyid[0]
        self.weight=-m.opt.gravity[2]*m.body_mass.sum()
        self.gaps=result[1].copy()
        return result

    def step(self,m,d):
        if not self.ready:return super().step(m,d)
        d.xfrc_applied[self.root,3]=self.M
        q=d.qvel.copy()
        if self.cfg.loss:
            m.dof_frictionloss[self.ids]=decay.limit(q[self.ids],*decay.GRID[DYN])
        i=self.i
        super().step(m,d)
        require(d.xfrc_applied[self.root,3]==self.M,"disturbance")
        if self.cfg.loss:
            require(np.array_equal(m.dof_frictionloss[self.ids],d.efc_frictionloss[self.ci]),'dry')
        for a,c in enumerate(d.contact):
            if c.efc_address<0:continue
            g,b=c.geom
            require(g==0 and b in self.index and c.frame[2]>.999999 and c.dim==3,'flat contact '+str((g,b,c.dim)))
            j=self.index[b]
            mj.mj_contactForce(m,d,a,self.force)
            f=c.frame.reshape(3,3).T@self.force[:3]
            mj.mj_jac(m,d,self.jac,None,c.pos,self.bodies[j])
            u=self.jac@q
            self.tau[i,j]+=self.jac[:,self.ids[j]]@f
            x,y,_=d.xaxis[self.joints[j]]
            self.rows.append((i,j,f[2],f[0],f[1],u[0],u[1],x,y))

    def finish(self):
        a=np.asarray(self.rows)
        residual=np.max(abs(self.tau-self.log[:,:,2]))
        require(residual<1.e-8,'torque reconstruction '+str(residual))
        values=project(a[:,2],a[:,3:5],a[:,5:7],a[:,7:9])
        np.testing.assert_allclose(values[:,5:].sum(1),(a[:,3:5]*a[:,5:7]).sum(1),atol=1.e-10)
        return dict(ij=a[:,:2].astype('int32'),vals=values,torque=self.tau,residual=residual,gaps=self.gaps,weight=self.weight,moment=self.M)

def trace(k,p,inputs):
    require((k,p) in BATCH and sha(HERE.parent/'SHA256SUMS')==PIN,'input')
    seed=sim.prior.seeded
    fn=seed.tilt
    runs=[]
    def construct(*args):
        runs.append(Observe(*args))
        runs[-1].M=roll_moment(p)
        return runs[-1]
    def initial(*args):return tilt(fn(*args),TRIALS[p])
    with patch.object(roll,'Monitor',construct),patch.object(seed,'tilt',initial):
        r,a,z,signals,previous=roll.predict(k,'SR9' if p=='SR9' else decay.FIX,inputs)
    require(len(runs)==1,'one observation')
    return runs[0].finish(),r,a,z,signals,previous

def worker(pair):
    k,p=pair
    d,r,a,z,s,prev=trace(k,p,INPUTS)
    d.update(t=a['t'],history=z['history'],tick=z['tick'],walk=z['walk'],mit=z['mit'],
        sensor_sha=real.fingerprint(z['sensor']),se2_sha=real.fingerprint(z['shaped']),
        state_sha=real.fingerprint(z['history']),mit_sha=real.fingerprint(z['mit']),
        load_sha=real.fingerprint(s),previous=prev)
    with (OUT/(k+p+'.npz')).open('xb') as fp:np.savez(fp,**d)
    print(k,p,len(d['ij']),d['residual'],flush=True)

def launch(out,n):
    global INPUTS,OUT
    require(1<=n<=4,'worker count')
    INPUTS=roll.prepare()
    OUT=out
    OUT.mkdir()
    with ProcessPoolExecutor(n) as pool:list(pool.map(worker,BATCH))

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
