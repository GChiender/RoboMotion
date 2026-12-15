"""Paired open-loop tape swaps. Other joints keep their original simulated MIT trace."""
import copy,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from . import tapes,free
from .free import MS,STEP,ARMS,require,base,DEV,CHECK,sha,row
from .context import HERE,load,write
from s2r_coast.load_contact import wheel_ids
SWAPS=[('free',0)]+[(k,ms) for ms in (100,0,300) for k in ('legs','wheels','all')]

def momentum(m,d):
    v=copy.copy(d)
    mj.mj_forward(m,v)
    mj.mj_subtreeVel(m,v)
    return v.subtree_angmom[1,2]

class Effects:
    def __init__(self,m,axes):
        self.m=m
        self.lookup={g:j for j,g in enumerate(wheel_ids(m,axes))}
        self.j=np.empty((3,m.nv))
        self.f=np.empty(6)
        require(m.body(1).name=='base_link','root')
    def account(self,d,velocity):
        # mj_step leaves position-dependent arrays and constraint forces at the pre-step state.
        m=self.m
        result=np.zeros((4,3))
        for i,c in enumerate(d.contact):
            if c.efc_address<0:continue
            b,e=c.geom
            if b and e:continue
            g=b or e
            require(g in self.lookup,'non-wheel ground contact')
            mj.mj_contactForce(m,d,i,self.f)
            rot=c.frame.reshape(3,3)
            f=(1 if b==0 else -1)*(self.f.reshape(2,3)@rot)
            x,y,_=c.pos-d.subtree_com[1]
            moment=x*f[0,1]-y*f[0,0]+f[1,2]
            mj.mj_jac(m,d,self.j,None,c.pos,m.geom_bodyid[g])
            vx,vy=self.j[:2]@velocity
            result[self.lookup[g]]+=f[0,2],moment,(vx*vx+vy*vy)*f[0,2]
        return result

def replay(w,start,tape,axes):
    m=w.model
    d=copy.copy(start)
    trace=np.empty((len(tape)+1,42))
    torque=np.empty((len(tape),16))
    contact=np.empty((len(tape),4,3))
    bound=np.minimum(tape[:,:,5],w.limit)
    fx=Effects(m,axes)
    before=momentum(m,d)
    for i,u in enumerate(tape):
        trace[i]=row(w,d)
        q,dq,ff,kp,kd,_=u.T
        tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
        torque[i]=np.clip(tau,-bound[i],bound[i])
        d.ctrl[w.ai]=torque[i]
        v=d.qvel.copy()
        mj.mj_step(m,d)
        contact[i]=fx.account(d,v)
    after=momentum(m,d)
    trace[-1]=row(w,d)
    require(all(np.isfinite(x).all() for x in (trace,torque,contact))
            and not any(x.number for x in d.warning),'nonfinite dynamics')
    return trace,torque,contact,np.array([before,after])

def block(w,ref,delay,init,t,dense,at,tx,u,swaps=SWAPS):
    sim=tapes.held(ref['tick'],ref['mit'],t[:-1],delay)
    axes=ref['axes']
    results=[]
    for kind,lead in swaps:
        bound=at-lead*MS
        controls=tapes.combined(t[:-1],delay,bound,sim,tx,u,kind)
        data=replay(w,init,controls,axes)
        changed=np.flatnonzero(np.any(sim!=controls,axis=(1,2)))
        n=changed[0]+1 if len(changed) else len(t)
        require(not len(changed) or t[n-1]>=bound,'early effect')
        np.testing.assert_array_equal(data[0][:n],dense[:n])
        results.append(data)
    states,tau,contacts,momentum=map(np.array,zip(*results))
    return dict(t=t,axes=axes,at=at,delay=delay,raw_time=tx,raw=u,sim=sim,
                arm=[k for k,v in swaps],lead=[v for k,v in swaps],x=states,tau=tau,contact=contacts,
                momentum=momentum)

def run(job):
    out,task=job
    k,args,p,blocks,arm=task
    w,ref,delay,cuts=free.parent(*task)
    done={}
    for name,snapshot,t,dense in cuts:
        record=block(w,ref,delay,snapshot,t,dense,*blocks[name])
        f=out/(name+'_'+arm+'.npz')
        with f.open('xb') as fp:np.savez_compressed(fp,**record)
        done[f.name]=sha(f)
        print(k,arm,name,len(t),done[f.name][:12],flush=True)
    return done

def pins():
    src=Path(__file__).parent
    return {p.name:sha(p) for p in [HERE/'plan.md',*[src/f for f in ('fork.py','free.py','tapes.py')],
        Path(free.prior.__file__),Path(free.phase.__file__),Path(base.__file__)]}

def execute(out,n):
    out.mkdir()
    config=pins()
    write(out/'配置.json',dict(references=free.REF,source=config,arms=ARMS,swaps=SWAPS,step_ns=STEP,raw_mit=True))
    for keys,cohort,link in [(DEV,'C','配置'),(CHECK,'D','C')]:
        tasks=[(out,free.inputs(k,raw,args,events,arm)) for k,raw,args,events in free.source(keys) for arm in ARMS]
        done={}
        with ProcessPoolExecutor(n) as pool:
            for r in pool.map(run,tasks):done.update(r)
        require(len(done)==8 and config==pins(),'completeness')
        write(out/(cohort+'.json'),dict(previous=sha(out/(link+'.json')),files=done))

if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]))
