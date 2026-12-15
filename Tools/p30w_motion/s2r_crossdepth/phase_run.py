"""Offline P30W replay. Contact changes only observe present simulated commands and speed."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_newaisle import grip_run as base
from s2r_newaisle.grip import WHEELS,configure
from s2r_newaisle.grip_fall import length
from s2r_newaisle.grip_run import Monitor,require,sha,records,extract,roll,real,STEP,MS,output,sample
from .phase import holding,FIT,ARMS,rank,select,shape,METRICS

OLD=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_newaisle/grip'
PIN='a65c469a6866275d30a2823d99dd2d42018946a5cd98eaa3ba1fcabe2e226a31'
def check():
    base.verify()
    path=OLD/'SHA256SUMS'
    require(sha(path)==PIN,'previous study')
    for line in path.read_text().splitlines():
        digest,p=line.split('  ',1)
        require(sha(Path(p))==digest,p)

def solve(key,r,a,peak):
    install,advance=Monitor.setup,Monitor.step
    n=len(a['t'])*40
    masks=np.zeros(n,dtype=bool)
    contacts=np.zeros(n,dtype=np.int32)
    start=[]
    fk=[]
    def setup(self,runner,*args):
        value=install(self,runner,*args)
        world=runner.world
        m=world.model
        self.engine=runner
        self.geo=base.hold.sim.verify_model(m,a['names'])
        self.g=np.r_[0,self.geo]
        self.fr=m.geom_friction[self.g].copy()
        self.count=-1
        self.active=False
        self.enabled=False
        require(np.array_equal(self.ids,np.asarray(world.vi[-4:])) and not world.delay[12:].any(),'lag or axes')
        require(holding(world.previous[12:]),'opening command')
        start.extend([world.previous[12:].copy(),m.qpos0[world.qi[:12]].copy()])
        return value
    def step(self,m,d):
        if not self.ready:return advance(self,m,d)
        i=self.i
        current=len(self.engine.targets)
        if current!=self.count:
            self.count=current
            self.active=holding(self.engine.world.previous[12:])
            enabled=self.active and peak>0
            if self.enabled!=enabled:
                if enabled:
                    configure(m,self.geo,peak)
                    m.geom_friction[0,2]=.00001
                else:
                    m.geom_condim[0]=3
                    m.geom_friction[self.g]=self.fr
                self.enabled=enabled
            if not self.enabled:
                require(m.geom_condim[0]==3 and np.array_equal(self.fr,m.geom_friction[self.g]),'residual change')
        if self.enabled:
            m.geom_friction[self.geo,2]=length(d.qvel[self.ids],peak)/1000.
        masks[i]=self.active
        if i%400==0:q=d.qpos.copy()
        advance(self,m,d)
        contacts[i]=d.ncon
        require(np.all(d.contact.dim==(6 if self.enabled else 3)),'wrong contact dimension')
        if i%400==0:
            rot=np.zeros(9)
            mj.mju_quat2Mat(rot,q[3:7])
            local=(d.geom_xpos[self.geo]-q[:3])@rot.reshape(3,3)
            target=shape((q-m.qpos0)[self.engine.world.qi[:12]][None])[0]
            fk.append(float(np.max(np.abs(local-target))))
    with patch.object(Monitor,'setup',setup),patch.object(Monitor,'step',step):
        z,_,previous=base.predict(key,r,a,set())
    grid=a['t'][0]+np.arange(n)*STEP
    replaymask=np.array([holding(x) for x in [start[0],*z['mit'][:,12:]]])
    np.testing.assert_array_equal(masks,replaymask[np.searchsorted(z['tick'],grid,'right')])
    require(max(fk)<1e-10 and masks.any() and (~masks).any(),'kinematics or modes')
    switch=np.flatnonzero(np.diff(masks))+1
    changes=[dict(key=key,arm=peak,step=int(i),board_ns=int(grid[i]),hold=int(masks[i]),
                  condim=6 if peak and masks[i] else 3,contacts=int(contacts[i])) for i in [0,*switch]]
    receipt=dict(key=key,arm=peak,steps=n,hold=int(masks.sum()),drive=int((~masks).sum()),
        switches=len(switch),hold_contacts=int(contacts[masks].sum()),drive_contacts=int(contacts[~masks].sum()),
        fk_checks=len(fk),fk_error_m=max(fk),start=int(grid[0]),seed=previous,mit=real.fingerprint(z['mit']),
        mask=real.fingerprint(masks),state=real.fingerprint(z['history']),input_sha=real.fingerprint(r['cmd_t'],r['cmd']))
    receipt.update({w+'_q0':float(x) for w,x in zip(WHEELS,start[1][:4])})
    return z,previous,grid,receipt,changes,start[1]

def split(case):
    if case is None:
        r,a,_=roll.ref.source('D12')
        parts=[('D'+v['pulse'],int(v['start_ns']),int(v['stop_ns'])) for v in real.load_rows(roll.lat.INDEX/'脉冲.csv')
               if v['clip']=='D' and int(v['pulse']) in (7,8,9,10)]
        require(len(parts)==4,'D sequence')
        return 'D1',r,a,parts
    key,on,off,r,a,*_=case
    return key,r,a,[(key,on,off)]

def trial(job):
    case,peak=job
    key,r,a,parts=split(case)
    index=base.order(r['joint_names'],a['names'])
    z,previous,grid,receipt,changes,offsets=solve(key,r,a,peak)
    rows={'运行':[receipt],'切换':changes,'自由':[],'逐轴':[],'初动':[],'保持':[],'逐轮':[],'几何':[]}
    for clip,on,off in parts:
        results=roll.evaluate(clip,0,r,a,z,previous,0,on,off)
        if peak==0:
            original,=[x for x in real.load_rows(OLD/'正式/自由.csv') if x['clip']==clip and float(x['arm'])==0]
            require(all(str(v)==original[k] for k,v in results.items()),'baseline changed')
        rows['自由'].append(dict(arm=peak,**results))
        rows['逐轴'].extend(dict(arm=peak,**q) for q in base.per_axis(clip,0,0,r,a,z,on,off))
        e,b=base.start_events(clip,peak,on,off,r,index,grid,z)
        rows['初动'].extend(e)
        if case is None:continue
        cutoff=int(base.source(key)['cutoff_ns'])
        require(b is not None and b[0]>=cutoff,'hold window invalid')
        w,s=base.measure(key,peak,'free',grid,z['history'],r,a,index,on,cutoff)
        rows['逐轮'].extend(w)
        rows['保持'].append(s)
        from .phase_hub import geometry
        rows['几何'].extend(geometry(clip,peak,r,index,grid,z['history'],on,cutoff,offsets))
    print(key,peak,receipt['steps'],receipt['switches'],flush=True)
    return rows

def training(rows):
    return [dict(clip=part['自由'][0]['clip'],arm=part['自由'][0]['arm'],
            hold=part['保持'][0]['wheel_rmse'],**{k:part['自由'][0][k] for k in METRICS[1:]}) for part in rows]

def execute(dest):
    check()
    raw,hashes=records()
    require(tuple(c[0]['clip'] for c in raw[:2])==FIT,'fit ordering')
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        fit=[extract(*j) for j in raw[:2]]
        initial=list(pool.map(trial,[(c,a) for a in (0.,.01,*ARMS) for c in fit]))
        values=training(initial)
        output(dest,'标定',values)
        output(dest,'排序',rank(values))
        best,partial=select(values)
        test=sorted({0.,.01,best,partial,8.})
        decision=dict(parent=PIN,fit=FIT,arms=ARMS,balanced=best,hold=partial,compare=test,
            scores=sha(dest/'标定.csv'),source=hashes,device=False,independent=False,promoted=False,
            urdf=base.hold.src.SHA,mujoco=mj.__version__,numpy=np.__version__)
        with (dest/'冻结.json').open('x') as f:print(json.dumps(decision,ensure_ascii=False,indent=2),file=f)
        print('FROZEN',best,partial,test,flush=True)
        more=[extract(*j) for j in raw[2:]]
        extended=list(pool.map(trial,[(c,a) for a in test for c in [None]+more]))
    results=initial+extended
    files={label:sum([r[label] for r in results],[]) for label in results[0]}
    for label,rows in files.items():output(dest,label,rows)
    require(len(files['初动'])==4*len(files['自由'])==len(files['逐轴'])//4 and
            len(files['运行'])==16+7*len(test) and len(files['几何'])==4*(16+6*len(test)),'coverage')
    print('DONE',{k:len(r) for k,r in files.items()},flush=True)

if __name__=='__main__':execute(Path(sys.argv[1]))
