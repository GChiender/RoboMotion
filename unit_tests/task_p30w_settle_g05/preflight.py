"""Executable G05 preflight only. No training, model import, network, or held-out episodes."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from contextlib import contextmanager
from itertools import product
import numpy as np
import mid_contract as contract
import patterns
from core_v01.world import World
from core_v02.residual import Residual,LIMIT,SLEW
from measure import ROOT,tl,rows
from settle import Transfer,ROOM
from reverse import yaw_rate

BEFORE=ROOT.parent/'task_p30w_pre_g05'
class Overlay(Residual,Transfer):
    """Test the existing joint range projection with the same physics and guards."""
    def reset(self):
        super().reset()
        self.prev_request=(0.,0.,0.)
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        pending=self.pending_action is not None
        if pending and (mode!='walk' or not contract.design.falling(self.prev_request,command)):
            self.pending_action=None
            raise ValueError('residual only on same-sign nonzero falling edge')
        self.prev_request=tuple(command)
        before=self.delta.copy()
        mit=super().step(omega,gravity,q,dq,command,mode)
        if pending:
            tl.need(np.all(abs(self.delta)<=LIMIT+1e-12) and np.all(abs(self.delta-before)<=SLEW+1e-12),'residual out of range')
        elif self.delta.any():
            raise ValueError('residual leak')
        return mit

class Observed(World):
    taps=None
    frames=None
    def reset(self,**kw):
        super().reset(**kw)
        self.samples=np.empty((self.frames*40,10))
        self.contact_callback=self.tick_sample
        self.boundary=self.decision_limit=0
        self.refs=np.zeros((self.frames,2))
        self.taps.append(self)
    def tick_sample(self,m,d):
        self.samples[self.tick-1,:6]=d.qvel[:6]
        self.samples[self.tick-1,6:]=d.qpos[3:7]
    def step(self,command,mode='walk'):
        u=super().step(command,mode)
        self.refs[self.tick//40-1]=self.controller.command_ref,self.controller.velocity[2]
        self.boundary+=np.sum(abs(self.controller.pre)>=15.)
        self.decision_limit+=np.sum(abs(u[12:,1])>=15.)
        return u

@contextmanager
def bind(physical=True):
    prev=contract.design.Controller,contract.Probe,patterns.Probe,contract.design.World
    try:
        contract.design.Controller=Transfer
        contract.Probe=patterns.Probe=Overlay
        if physical: contract.design.World=Observed
        yield
    finally:
        contract.design.Controller,contract.Probe,patterns.Probe,contract.design.World=prev
        Observed.taps=None

def audit(job):
    i,c,mu=job
    s=contract.source(c)
    Observed.frames=65+len(s)
    Observed.taps=[]
    with bind():
        row,trace=contract.pair(job)
        taps=Observed.taps
        a,b=taps[0],taps[-1]
        assert a is not b and isinstance(b.controller,Overlay)
        assert a.tick==b.tick==Observed.frames*40
        np.testing.assert_array_equal(a.samples,b.samples)
        np.testing.assert_array_equal(a.refs,b.refs)
        np.testing.assert_array_equal(a.refs[:,0],np.r_[np.zeros(65),contract.shape(s)])
        np.testing.assert_allclose(a.refs[:,1],a.refs[:,0],atol=1e-14,rtol=0.)
        assert a.boundary==b.boundary and a.decision_limit==b.decision_limit==row['limits']
        u=a.samples
        assert np.isfinite(u).all()
        w,x,y,z=u[:,6:].T
        gy,gz=-2*(y*z+w*x),2*(x*x+y*y)-1
        psi=abs(-(gy*u[:,4]+gz*u[:,5])/(gy**2+gz**2))
        vel,om=np.split(u[-1000:,:6],2,axis=1)
        speed,omega=[np.linalg.norm(v,axis=1).max()for v in (vel,om)]
        xy=trace['qpos'][-93:,:2]
        return dict(**row,pre=a.boundary,peak_body=abs(u[:,5]).max(),peak_heading=psi.max(),
             peak_xy=np.linalg.norm(xy-xy[0],axis=1).max(),physical_steps=a.tick,
             quiet500=int(speed<.03 and omega<.06),last_speed=speed,last_rate=omega,
             projected=a.controller.projections,peak_allocated=a.controller.allocated_peak,
             physical_sha=sha256(u.tobytes()).hexdigest())

def frozen():
    d=json.loads((BEFORE/'design.json').read_text())
    v=d['proposed']
    tl.need(not d['training_authorized'] and d['decision']=='defer','original lock')
    a=v['profiles_per_round']*v['slowdown_ticks']
    assert a==v['batch'] and a%v['minibatch']==0
    assert v['rounds_max']*a==v['max_samples']==3600
    assert v['rounds_max']*v['epochs']*a//v['minibatch']==v['max_updates']==72
    assert tuple(v['diagnostic_mu'])==tuple(sorted(contract.design.SURFACES))
    assert v['network']==[271,128,64,17] and v['fixed_checkpoint']==36
    assert len(contract.PLAN)==200 and len({contract.source(c).tobytes() for c in contract.PLAN})==200
    np.testing.assert_array_equal(LIMIT,np.repeat(v['residual_per_limb'],4))
    np.testing.assert_array_equal(SLEW,v['slew_fraction']*LIMIT)
    assert v['sample_kl_hard']==.03 and v['kl_soft']==[.005,.02]
    assert not v['holdout']['executed']
    before=rows(BEFORE/'result/contract/零输出一致性.csv')
    jobs=[(i,c,mu)for i,c in enumerate(contract.PLAN)for mu in contract.design.SURFACES]
    for (i,c,mu),r in zip(jobs,before,strict=True):
        assert all(str(z)==r[k]for k,z in dict(case=i,mu=mu,**c).items())
        assert sha256(contract.source(c).tobytes()).hexdigest()==r['raw_sha']
    return jobs

def check_coupled(job):
    with bind(False):return patterns.case(job)

def run(out,kind,n,workers):
    jobs=frozen()[:n]
    out.mkdir(exist_ok=True,parents=True)
    if kind=='coupled':
        ds=rows(out/'mid.csv')
        jobs=[(*j,float(r['final_deg'])) for j,r in zip(jobs,ds,strict=True)]
    data=[]
    with ProcessPoolExecutor(workers)as pool:
        for i,r in enumerate(pool.map(audit if kind=='mid' else check_coupled,jobs),1):
            if kind=='mid':data.append(r)
            else:data.extend(r)
            if i%50==0:print(kind,i,flush=True)
    tl.table(out/(kind+'.csv'),data)
    print('complete',kind,len(data))
    if kind=='mid':
        for mu in contract.design.SURFACES:
            rs=[r for r in data if r['mu']==mu]
            if rs:print(mu,len(rs),'checks',*[sum(r[k]for r in rs)for k in ('steps','active','pre','clips','limits','quiet500','zero_exact')],'max',*[round(max(abs(r[k])for r in rs),4)for k in ('peak_body','peak_heading','error_deg')])
if __name__=='__main__':
    run(ROOT/sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 600, int(sys.argv[4])if len(sys.argv)>4 else 16)
