"""Matched interventions only after a verified stop decision. No hardware adapter."""
import numpy as np
import mujoco as mj
from unittest.mock import patch
from .checkpoint import *
from pathlib import Path
ARMS={'original':(12,False),'factory':(5,False),'blend':(12,True),'both':(5,True)}
N=120
def change(target,prior,index,kd,blend):
    if kd not in (5,12) or index<0 or target.shape!=(16,6) or np.any(target[-4:,1]!=0.) or not np.isfinite(target).all():
        raise ValueError('invalid stop')
    out=target.copy()
    out[-4:,4]=kd
    if blend and index<4:
        a=(index+1)/5.
        out[:12,0]=a*target[:12,0]+(1-a)*prior[:12,0]
    return out

def world_force(pair,frame,local):
    if (pair[0]==0)==(pair[1]==0):raise ValueError('ground')
    return (1 if pair[0]==0 else -1)*(np.asarray(local[:3])@np.reshape(frame,(3,3)))

def signature():
    from s2r_traction import hold_plant
    from s2r_contact import grade_transfer
    from . import checkpoint
    files=[Path(x.__file__) for x in (hold_plant,grade_transfer,checkpoint)]+[Path(__file__)]
    files+=[HERE/k for k in ('分组.md','起点.json','plan.md')]
    return dict(code={p.name:sha(p) for p in files},arms=list(ARMS),parent=PIN,mujoco=mj.__version__,ticks=N)

def restore(job):
    r,h,_=job
    f=HERE/'初态'/(key(r)+'.npz')
    rec=json.loads((HERE/'起点.json').read_text())[key(r)]
    require(sha(f)==rec['initial'] and h==rec['trace'],'checkpoint')
    w,p=setup(job)
    with np.load(f,allow_pickle=False) as a:
        mj.mj_setState(w.model,w.data,a['checkpoint'],mj.mjtState.mjSTATE_INTEGRATION)
        w.aged=tuple(a[k] for k in ('omega','down','q','dq'))
        w.previous=a['previous']
        w.steps=int(a['z'])
    w.actor.driver.mode=True
    # The new standing actor resets on mode switch. Prime only the Hold arm.
    from s2r_contact.grade import Hold
    closure=dict(zip(w.actor.step.__code__.co_freevars,w.actor.step.__closure__))
    brake=closure['brake'].cell_contents
    require(isinstance(brake,Hold) and not brake.armed,'unexpected controller')
    brake.apply([.01,0.,0.],w.previous)
    p.phase.append(False)
    return w,p

def simulate(job,arm,src,folder):
    c,s,m,z=src
    w,p=restore(job)
    d,model=w.data,w.model
    require(np.array_equal(state(w),s[z]) and np.array_equal(w.previous,m[z-1]),'seed')
    require(model.geom(0).name=='floor' and model.nv==22,'geometry')
    ids=[model.geom(k+'_foot_0').id for k in ('FL','FR','RL','RR')]
    require([model.joint(model.dof_jntid[j]).name.split('_')[0] for j in w.vi[-4:]]==['FL','FR','RL','RR'],'axes')
    raw=w.actor.step
    def actor(*args):
        target=raw(*args)
        return change(target,m[z-1],len(mit),*ARMS[arm])
    w.actor.step=actor
    force=np.zeros((N*40,4,3))
    torque=np.empty((N*40,16))
    residual=np.empty((N*40,3))
    buf=np.zeros(6)
    actual=mj.mj_step
    ix=0
    def hook(model,d):
        nonlocal ix
        actual(model,d)
        for j in range(d.ncon):
            contact=d.contact[j]
            pair=contact.geom
            if pair[0]!=0 and pair[1]!=0:continue
            k=ids.index(int(pair[0]+pair[1]))
            mj.mj_contactForce(model,d,j,buf)
            force[ix,k]+=world_force(pair,contact.frame,buf)
        residual[ix]=force[ix].sum(axis=0)-d.qfrc_constraint[:3]
        torque[ix]=d.ctrl[w.ai]
        ix+=1
    copy=mj.MjData(model)
    def center():
        copy.qpos[:]=d.qpos;copy.qvel[:]=d.qvel
        mj.mj_kinematics(model,copy)
        mj.mj_comPos(model,copy)
        mj.mj_comVel(model,copy)
        mj.mj_subtreeVel(model,copy)
        return copy.subtree_linvel[1].copy()
    states=[state(w)]
    com=[center()]
    mit=[]
    with patch.object(mj,'mj_step',hook):
        for j in range(N):
            cmd,hit=p.step(w,c[z+j,2:5])
            require(not hit,'collision')
            mit.append(cmd)
            states.append(state(w))
            com.append(center())
    require(ix==N*40 and np.max(abs(residual))<1e-7,'contact force balance')
    states=np.array(states)
    if arm=='original':
        require(np.array_equal(states,s[z:z+N+1]) and np.array_equal(mit,m[z:z+N]),'diverged '+key(job[0]))
    mass=model.body_mass.sum()
    with (folder/(arm+'.npz')).open('xb') as f:
        np.savez_compressed(f,state=states,com=com,mit=mit,force=force,torque=torque,
          mass=mass,residual=np.max(abs(residual)),axis=s[(int(job[0]['request'])+3200)//20,:2]-s[(int(job[0]['request'])+3200)//20-5,:2],
          prior=m[z-1],previous=s[z-1],zero=c[z,0])
    return float(np.max(abs(residual)))
def group(job):
    folder=HERE/'对照'/key(job[0])
    folder.mkdir(exist_ok=True)
    src=parent(job)
    answers={}
    for arm in ARMS:
        f=folder/(arm+'.npz')
        if not f.exists():
            simulate(job,arm,src,folder)
        answers[arm]=sha(f)
    return key(job[0]),answers
def batch(n):
    dest=HERE/'对照'
    dest.mkdir(exist_ok=True)
    conf=HERE/'试验.json'
    if not conf.exists():put(conf,signature())
    require(json.loads(conf.read_text())==signature(),'changed')
    with ProcessPoolExecutor(n) as pool:
        items=[pool.submit(group,job) for job in jobs()]
        digests={}
        for i,f in enumerate(as_completed(items),1):
            k,v=f.result()
            digests[k]=v
            print(i,k,len(v),flush=True)
    put(HERE/'分支摘要.json',dict(sorted(digests.items())))
if __name__=='__main__':batch(int(sys.argv[1]))
