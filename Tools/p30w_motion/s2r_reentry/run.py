"""Causal wide-depth veto in the frozen SR9 closed-loop runner. Only the simulator draws targets."""
import hashlib,sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import numpy as np
from s2r_clearview import experiment as prior,phase,feed
from s2r_clearview.experiment import old,study,require,load,write,sha
from s2r_sweep.layout import route
from .context import HERE
from . import gate,vision

def geometry(d,s,k):
    cfg=d['cfg'];c=cfg['conditions'][k][s];m=cfg['maps'][s]
    start=np.array(m['start'])
    u=cfg['closures'][s]['legs'][0][0]-start
    f=u/np.linalg.norm(u)
    axis=np.array([-f[1],f[0]])
    if not c['target']:return False,tuple(f)
    require(c['distance']==1.4 and c['line_offset']==0 and c['reference']==c['at']+c['start']
            and np.allclose(c['anchor'],[*start,math.atan2(f[1],f[0])]),'center')
    point=start+1.4*f
    def clear(x):return route.clear(m,tuple(point+c['side']*.72*axis),tuple(point-c['side']*x*axis),.14)
    require(clear(1.75),'original crossing')
    return bool(clear(3.)),tuple(f)

class Images:
    def __init__(self,d,s,k,deg,height,restrict):
        self.s=s
        cfg=d['cfg']
        self.c=cfg['conditions'][k][s]
        possible,f=geometry(d,s,k)
        self.extended=possible and not restrict
        self.r=vision.Wide(s,cfg['maps'][s],deg,height,f)
        self.deg=deg
        self.near=vision.Follow(self.r.reference[:,vision.CENTER],deg,self.r.grade)
        self.photos=[];self.frames=[];self.stamp=-120
    def capture(self,t,q):
        if t<-120:return
        at=feed.pose_clock(self.stamp)
        if t<at:return
        require(t==at,'exposure skipped')
        k=self.stamp
        x=vision.position(self.c['side'],k-self.c['reference'],self.extended) if self.c['target'] else None
        rgbd=self.r.frame(self.deg,q,x)
        vote=self.r.sample(k,rgbd)
        visible=rgbd if x is None or abs(x)<=1.75 else self.r.frame(self.deg,q,None)
        clip=visible[:,vision.CENTER]
        base=self.near.sample(k,clip)['follow20']
        digest=hashlib.sha256(rgbd.tobytes()+clip.tobytes()).hexdigest()
        self.photos.append((q.copy(),digest))
        self.frames.append([self.s,k,k+80,bool(base['warning']),base['quality'],
            bool(vote['warning']),vote['quality'],bool(vote['outer']),bool(vote['inner'])])
        self.stamp+=50

class Bus:
    def __init__(self,s,mode,frames):
        self.guard=gate.Forecast(s);self.j=0;self.mode=mode;self.frames=frames
        self.audit=[]
    def read(self,t):
        wide=[];emergency=[]
        while self.j<len(self.frames) and self.frames[self.j][2]<=t:
            s,k,u,b,q,v,w,far,inside=self.frames[self.j]
            require(v==(w=='ok' and (far or inside)),'risk encoding')
            self.j+=1
            wide.append((s,k,u,v,w))
            both=self.mode=='direct'
            emergency.append((s,k,u,b or (both and v),'uncertain' if q!='ok' or (both and w!='ok') else 'ok'))
        near=any(z[3] for z in emergency)
        self.guard.advance(t,wide,bool(near))
        self.audit.append([t,self.j,self.guard.phase,self.guard.rx.stamp,self.guard.rx.fault])
        return emergency
    def adapter(self):
        g=self.guard
        class Predict(prior.adapter()):
            def tick(self,t,stopped,**kw):
                r=super().tick(t,stopped,**kw)
                grant=g.permit(t,'RESUME' in r['effects'] and r['proof']=='relocalized')
                r.update(pre_forecast=r['permit'],forecast=g.phase)
                r['permit']=r['permit'] and grant
                return r
        return Predict

def one(args):
    root,model,d,opts=args
    batch,s,k,mode,view,height,restrict=opts
    j=[batch,'medium',s,k,'lookout']
    base=old.folder(root,j)/k/'lookout'
    image=Images(d,s,k,view,height,restrict)
    bus=Bus(s,mode,image.frames)
    class Rig(old.mission.Sensors):
        def update(self,t,w,*args,**kw):
            image.capture(t,w.data.qpos)
            return super().update(t,w,*args,**kw)
    adapter=bus.adapter if mode=='forecast' else prior.adapter
    try:
        with patch.object(old.mission,'Sensors',Rig),patch.object(old,'deliver',lambda stream:bus.read),patch.object(old.baseline,'adapter',adapter):
            rec=old.run((root,model,d,j))
    finally:image.r.render.close()
    q,digest=zip(*image.photos)
    evidence=base/(s+'-wide.npz')
    np.savez_compressed(evidence,q=q,pixels=digest)
    token=base/(s+'-visible.json')
    write(token,dict(frames=image.frames,audit=bus.audit))
    return dict(episode=opts,rec=rec,extended=image.extended,geometry=image.r.digest,
        captures=len(q),poses=sha(evidence),events=sha(token))

def pins():
    return {p.name:sha(p) for p in (Path(__file__),Path(gate.__file__),Path(vision.__file__),
        HERE/'plan.md',Path(phase.__file__),Path(feed.__file__))}

def generate(stage):
    dd,_=phase.build()
    jobs=[];cases={}
    for n in (900,1800,100):
        d=dd['new'+str(n)]
        for s in prior.PILOT:
            for k in ['avoid_left','avoid_right']:
                far,_=geometry(d,s,k)
                if stage=='pilot':
                    if not (n==900 and far):continue
                    modes=['direct','forecast','reference']
                elif stage=='matched':
                    modes=['forecast','reference']
                elif stage=='truncated':
                    if not (n!=100 and far):continue
                    modes=['forecast']
                else:raise ValueError('group')
                for mode in modes:
                    batch=mode+str(n)
                    cases[batch]=d
                    jobs.append([batch,s,k,mode,0,.55,stage=='truncated'])
    return dict(stage=stage,device=False,cases=cases,jobs=jobs,inputs=pins(),parent=phase.plan()['inputs'])

def launch(root,n,plan):
    require(1<=n<=24 and not root.exists() and plan['inputs']==pins(),'new work')
    root.mkdir()
    write(root/'设计.json',plan)
    model=study.model()
    tasks=[]
    for opts in plan['jobs']:
        batch,s,k,*_=opts;d=plan['cases'][batch]
        p=root/batch/'medium'/k/'lookout/mask/alert'
        if not p.exists():study.runs.e.previous.sim.tx.prepare(p,d['cfg']['maps'])
        tasks.append((root,model,d,opts))
    require(len({tuple(j[:3]) for j in plan['jobs']})==len(tasks)>0,'roster')
    print('PREPARED',len(tasks),flush=True)
    with ProcessPoolExecutor(n) as pool:
        futures=[pool.submit(one,t) for t in tasks]
        for f in as_completed(futures):f.result()
        require(pins()==plan['inputs'],'source drift')
        write(root/'回执.json',[f.result() for f in futures])

if __name__=='__main__': launch(Path(sys.argv[1]),int(sys.argv[2]),generate(sys.argv[3]))
