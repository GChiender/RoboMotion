"""Matched zero-command friction changes at historically active straight holds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_margin import common,linger,slide
from s2r_mission import branch
from s2r_mission.branch import g,m,sim,csv_out,require,read
from . import age,batch

SITES=('P11','P129','P19','P01','P101','P103')
METHODS=('base','straight','raw100','sync100')
CONDITIONS={'dry':(None,0,False),'ice1':(.02,50,False),'ice2':(.04,100,False),
            'frozen1':(.02,50,True),'frozen2':(.04,100,True)}
WINDOW=220
PLAN=batch.PLAN.with_name('surface.md')

def sample(u):
    x,y,h,_=sim.packet(u)
    return (x,y,sim.gc.heading(sim.instant(x,y,h)))

def action(kind):
    if kind=='base':return m.watch.Bounded('ramp')
    return (common.Straight if kind=='straight' else age.delayed(*batch.MODES[kind]))('ramp')

def run_one(job):
    source,scene,r,out=job
    site=r['site'];f=source/r['path']
    require(m.sha(f)==r['trace'],'trace identity')
    with np.load(f) as z:
        control=z['command']; obs=z['observations']; history=z['mit']; truth=z['plant'];warm=z['warm']
    first=int(r['applied_ms'])//20
    k=int(np.flatnonzero(abs(control[:first+1]).max(1)>1.e-10)[-1]+1)
    cut=first+10
    require(k>7 and not control[k:cut].any() and abs(history[first:cut,-4:,2]).max(1).min()>0,'active interval')
    _,goal,heading,_=m.load(f.with_name('review.json'))['tasks'][int(obs[k,1])]
    def verify(u,j,mit):
        x=warm[j+160] if j<0 else truth[j,:13]
        require(np.array_equal(linger.output(u),x) and (j<0 or np.array_equal(history[j],mit)),f'{site} replay {j}')
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(
        g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'):
        w,p=sim.setup(scene,'DW','sr9')
        branch.hook(w)
        for j in range(-160,k-1):
            mit,hit=p.step(w,control[j] if j>=0 else np.zeros(3))
            require(not hit and not hasattr(p,'issue'),'original contacts')
            verify(w,j,mit)
        result={}
        rawstep=g.mj.mj_step
        def measure(model,data):
            rawstep(model,data)
            clock.append(data.qvel[:6].copy())
        for kind in METHODS:
            for label,(coef,length,freeze) in CONDITIONS.items():
                hold=action(kind)
                if kind in ('raw100','sync100'):
                    hold.xy.extend(map(tuple,obs[k-6:k-1,2:4]))
                def attach(u):
                    before=u.actor.step
                    def apply(omega,down,q,v,cmd):
                        raw=before(omega,down,q,v,cmd)
                        if kind!='base':hold.observe(*pos,goal,heading)
                        out=hold.apply(cmd,q[-4:],v[-4:],raw)
                        sensor.append([*pos,*q[-4:],*v[-4:],float(hold.unreliable)])
                        return out
                    u.actor.step=apply
                with patch.object(branch,'hook',attach):u,probe=branch.duplicate(w,p)
                pose=[];orders=[];clock=[];sensor=[]
                floor=u.model.geom_friction[0,0]
                def mu(x):return coef if changing else g.mu(x)
                with patch.object(g.hold_plant,'mu',mu),patch.object(g.mj,'mj_step',measure):
                    for j in range(k-1,cut+WINDOW):
                        pos=sample(u)
                        if j==cut:anchor=pos[:2]
                        if j>=cut and freeze:pos=(*anchor,pos[2])
                        changing=cut<=j<cut+length
                        u.model.geom_friction[0,0]=coef if changing else floor
                        mit,hit=probe.step(u,control[j] if j<k else np.zeros(3))
                        require(not hit and not hasattr(probe,'issue'),'new contacts')
                        if j==k-1 or (j<cut and kind=='straight'):verify(u,j,mit)
                        pose.append(linger.output(u));orders.append(mit)
                v=np.array(clock).reshape(len(pose),40,6)
                peak=np.column_stack([np.linalg.norm(v[:,:,:2],axis=2).max(1),np.linalg.norm(v[:,:,3:],axis=2).max(1)])
                for field,value in [('pose',pose),('mit',orders),('peaks',peak),('reading',sensor),
                                    ('mu',probe.mu),('load',probe.load)]:
                    result[kind+'_'+label+'_'+field]=np.array(value)
        with (out/(site+'.npz')).open('xb') as fd:np.savez_compressed(fd,**result)
        print('validated',site,k,first,cut,flush=True)
        return dict(site=site,start=k-1,first=first,cut=cut,end=cut+WINDOW,source=r['trace'],file=m.sha(out/(site+'.npz')))

def run(o,dest,n,sites=SITES):
    source=o/'视觉/停靠裕量01'
    selected={r['site']:r for r in read(source/'共模核验/任务.csv') if r['model']=='sr9' and r['condition']=='normal'}
    maps=m.load(source/'全图/地图.json')
    dest.mkdir()
    m.write(dest/'设计.json',dict(sites=list(sites),methods=list(METHODS),conditions=CONDITIONS,window=WINDOW,
              plan=m.sha(PLAN),code=m.sha(Path(__file__)),clock=m.sha(Path(age.__file__)),archive=m.sha(source/'SHA256SUMS')))
    with ProcessPoolExecutor(n) as pool:
        records=list(pool.map(run_one,[(source,maps[s],selected[s],dest) for s in sites]))
    csv_out(dest/'注入.csv',records)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
