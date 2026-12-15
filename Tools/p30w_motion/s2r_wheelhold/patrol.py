"""Offline closed-loop terrain stress. Only wheel friction changes."""
from pathlib import Path
from unittest.mock import patch
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
import numpy as np
import mujoco as mj
from s2r_station import contact as c,tour,run
from s2r_station.rooms import load,write
from .roll import HERE,OLD,require,sha,WHEELS,PIN
from .decay import limit,FIX,GRID

DYNAMIC='C05_v100'
SCHEDULE={'SR9':c.SITES,FIX:tuple('K'+str(i) for i in (601,602,611,614,620,623,629,632)),DYNAMIC:tour.IDS}

def admissible(arm,site):return arm in SCHEDULE and site in SCHEDULE[arm]

def design(arm,site):
    require(admissible(arm,site) and sha(OLD/'SHA256SUMS')==PIN,'unknown patrol trial')
    base=HERE/'校验'
    files=[base/'冻结.json',base/'变速/冻结.json',HERE/'巡检计划.md',Path(__file__),Path(__file__).with_name('decay.py')]
    require(load(files[0])['selected']==FIX and load(files[1])['selected']==DYNAMIC,'selection')
    d,mode,r,entry=tour.design(site)
    d['wheelhold']=dict(name=arm,mode=mode,device=False,pins=[sha(f) for f in files])
    return d,mode,r,entry

class Friction:
    def __init__(self,arm):
        self.arm=arm;self.original=c.experiment.sim.setup
        self.forward=mj.mj_step;self.m=None
        self.steps=0;self.audits=0;self.maximum=0.
        self.total=np.zeros(4)
    def prepare(self,*args,**kwargs):
        require(self.m is None,'one world')
        w,p=self.original(*args,**kwargs)
        m=self.m=w.model
        self.d=w.data
        self.ids=ids=np.asarray(w.vi[-4:])
        require(tuple(m.joint(m.dof_jntid[i]).name for i in ids)==tuple(s+'_foot_joint' for s in WHEELS)
            and m.opt.timestep==.0005 and not m.dof_frictionloss[ids].any()
            and not m.dof_armature[ids].any() and np.all(m.dof_damping[ids]==1.),'wheel parameters')
        if self.arm!='SR9':
            m.dof_frictionloss[ids]=.75
            m.dof_solref[ids,0]=.005
            m.dof_solimp[ids,:2]=.99
        return w,p
    def step(self,m,d):
        if self.m is None:return self.forward(m,d)
        require(m is self.m and d is self.d,'different world')
        if self.arm==DYNAMIC:
            m.dof_frictionloss[self.ids]=limit(d.qvel[self.ids],*GRID[DYNAMIC])
        self.forward(m,d)
        if self.arm!='SR9':
            if self.steps==0:
                inds=np.flatnonzero(d.efc_type[:d.ne+d.nf]==int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF))
                keys=d.efc_id[inds].tolist()
                self.ci=inds[[keys.index(i) for i in self.ids]]
            f=abs(d.efc_force[self.ci])
            if self.steps%31==0:
                require(np.array_equal(d.efc_id[self.ci],self.ids) and
                    np.array_equal(m.dof_frictionloss[self.ids],d.efc_frictionloss[self.ci]),'not applied')
                self.audits+=1
            require((f<=m.dof_frictionloss[self.ids]+1.e-9).all(),'solver bound')
            self.maximum=max(self.maximum,max(f))
            self.total+=f
        self.steps+=1
    def record(self):
        require(self.steps>6400 and self.steps%40==0 and (self.maximum==0)==(self.arm=='SR9'),'step count')
        return dict(arm=self.arm,steps=self.steps,checks=self.audits,peak_Nm=float(self.maximum),
                    mean_Nm=(self.total/self.steps).tolist())

def worker(args,*,arm,mode):
    grip=Friction(arm)
    with patch.object(c.experiment.sim,'setup',grip.prepare),patch.object(mj,'mj_step',grip.step):
        entry=c.worker(args,mode=mode,event='ok')
    entry['friction']=grip.record()
    return entry

def single(root,arm,site):
    d,mode,_,_=design(arm,site)
    dest=root/arm/site
    dest.mkdir(parents=True)
    run.invoke(dest/run.G,1,d,partial(worker,arm=arm,mode=mode))
    run.assess(dest/run.G,dest/'核验',1,d)

def jobs():
    return [(k,s) for k,sites in SCHEDULE.items() for s in sites]

def batch(root,n):
    require(1<=n<=18,'jobs')
    root.mkdir(exist_ok=True)
    def one(pair):
        arm,site=pair
        p=root/arm/site
        if (p/'核验/单穿.json').exists():
            print('retained',arm,site,flush=True)
            return True
        require(not p.exists(),'preserve unfinished run')
        with (root.parent/(arm+'-'+site+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-Bu','-m','s2r_wheelhold.patrol','single',root,arm,site],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        print('result',arm,site,result.returncode,flush=True)
        return result.returncode==0
    with ThreadPoolExecutor(n) as pool:require(all(list(pool.map(one,jobs()))),'incomplete runs')

if __name__=='__main__':
    cmd,path,*args=sys.argv[1:]
    if cmd=='single':single(Path(path),*args)
    elif cmd=='batch':batch(Path(path),int(args[0]))
    else:raise ValueError('mode')
