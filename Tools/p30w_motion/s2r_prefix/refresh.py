"""Hold the policy action while independently updating stand wheel feedforward."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_contact.policy import prior
from . import run as sim
from .run import sha,write,require,DEV,CHECK,HERE,load
ARMS=('sr9','wheel','full','rolling')

def interleave(last,stand,position,walking):
    if walking:return last
    require(stand.anchor is not None and np.isfinite(position).all(),'missing stand anchor')
    out=last.copy()
    out[12:,2]=stand.update(False,np.clip(position,-12.5,12.5))
    return out

class Targets(list):
    """Hook at Aligned's fire tick, before delayed actuation. Retain previous arrays unchanged."""
    def __init__(self,runner,offset):
        super().__init__()
        self.r=runner
        self.shift=offset
        self.q=[]
    def append(self,target):
        k=len(self)
        r=self.r
        require(r.world.previous is target,'delivery boundary')
        q=r.pos[12:]+self.shift
        self.q.append(q.copy())
        if not r.fire[k]:
            require(k and target is self[-1] and r.walking[k]==r.walking[k-1],'mode')
            r.world.previous=target=interleave(target,r.actor.feed.stand,q,r.walking[k])
        super().append(target)

def verify(z,old,raw):
    for k in ('tick','index','t','walk','shaped','log','offset','axes','gaps'):
        np.testing.assert_array_equal(z[k],old[k])
    q=np.clip(raw,-12.5,12.5)
    u=z['mit']
    np.testing.assert_array_equal(raw[z['index']],z['observed_q'][:,12:])
    changes=np.zeros(len(u),dtype=bool)
    changes[z['index']]=True
    between=np.flatnonzero(~changes)
    for col in (0,1,3,4,5):np.testing.assert_array_equal(u[between,:,col],u[between-1,:,col])
    np.testing.assert_array_equal(u[between,:12,2],u[between-1,:12,2])
    walking=between[z['walk'][between]]
    np.testing.assert_array_equal(u[walking],u[walking-1])
    hold=between[~z['walk'][between]]
    wanted=u[hold-1,12:,2]+prior.CFG['cutoff_kp']*(q[hold-1]-q[hold])
    np.testing.assert_allclose(u[hold,12:,2],wanted,rtol=0,atol=1e-12)
    changed=hold[np.any(u[hold,12:,2]!=u[hold-1,12:,2],axis=1)]
    until=z['tick'][changed[0]] if len(changed) else z['tick'][-1]+1
    for clock,field in (('tick','mit'),('t','x')):
        take=z[clock]<until
        np.testing.assert_array_equal(z[field][take],old[field][take])
    return dict(hold=len(hold),changed=len(changed),first_ns=int(until) if len(changed) else None)

def work(task):
    out,orig,key,b,args,p=task
    buf=[]
    original=sim.phase.independent
    def new(*values):
        r=original(*values)
        views,gaps,offset=sim.install(r,p,b)
        require(not r.targets,'state')
        r.targets=Targets(r,offset if b!='sr9' else np.zeros(4))
        buf.append((r,views,gaps,offset))
        return r
    with patch.object(sim.base,'HERE',HERE),patch.object(sim.phase,'independent',new):
        z=sim.base.integrate(**args,slot=0,ordinal=0)
    (r,observed,gaps,offset),=buf
    z.update(index=np.flatnonzero(r.fire),observed_q=np.array(observed),gaps=gaps,offset=offset,
             shaped=r.shaped,walk=r.walking,log=np.array(r.log),delay=r.delay)
    q=np.array(r.targets.q)
    name=key+'_'+b+'.npz'
    with np.load(orig/name) as old:checks=verify(z,old,q)
    with (out/name).open('xb') as stream:np.savez_compressed(stream,**z)
    h=sha(out/name)
    print(name,checks,flush=True)
    f=out/(key+'_'+b+'_angles.npz')
    with f.open('xb') as fd:np.savez_compressed(fd,angles=q)
    return name,dict(**checks,sha=h,angles=sha(f))

def execute(out,orig,n):
    out.mkdir()
    meta=dict(pins=sim.pins(),clock=sha(Path(__file__)),plan=sha(HERE/'前馈计划.md'),arms=ARMS,previous=sha(orig/'复核.json'))
    write(out/'方案.json',meta)
    for keys,label in [(DEV,'开发'),(CHECK,'复核')]:
        files=load(orig/(label+'.json'))['sha']
        tasks=[]
        for key,raw,args,mode in sim.base.read(keys):
            p=sim.inputs(key,raw,args)
            for b in ARMS:
                f=orig/(key+'_'+b+'.npz')
                require(sha(f)==files[f.name],'previous')
                tasks.append((out,orig,key,b,args,p))
        with sim.ProcessPoolExecutor(n) as pool:done=dict(pool.map(work,tasks))
        require(meta['pins']==sim.pins() and meta['clock']==sha(Path(__file__)),'source drift')
        write(out/(label+'.json'),dict(files=done,previous=sha(out/('开发.json' if keys==CHECK else '方案.json'))))

if __name__=='__main__':execute(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
