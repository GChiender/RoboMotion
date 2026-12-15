"""Run the frozen graph and SR9 in a local process, replacing only camera pixels."""
from pathlib import Path
from unittest.mock import patch
from functools import partial
from PIL import Image
import sys
from s2r_jointpatrol import experiment as ex,final,record
from s2r_jointpatrol.experiment import sha,require
from s2r_blind import world as driver
from . import scene,world
from .context import HERE,load,write

GROUPS={'空场':'guard_empty_clear_forecast','单穿':'guard_once_late_forecast','后向':'guard_empty_clear_forecast'}
PRIOR=ex.HERE
source=ex.one

def inputs():
    return {p.name:sha(p) for p in [Path(__file__),Path(scene.__file__),Path(scene.__file__).with_name('rays.cc'),
           Path(world.__file__),Path(driver.__file__),HERE/'场景.json',HERE/'plan.md',PRIOR/'新图/设计.json',
           PRIOR.parent/'SHA256SUMS']}

def plan(group):
    spec=final.plan('新图')
    require(spec==load(PRIOR/'新图/设计.json') and not spec['device'],'upstream design')
    tasks=[j for j in spec['jobs'] if j[0]==GROUPS[group]]
    require(len(tasks)==32,'tasks')
    return dict(spec,group=group,jobs=tasks,sensor=inputs())

def one(args):
    root,model,d,opts=args
    b,s,k=opts[:3]
    layout=d['cfg']['maps'][s]
    scene_map=load(HERE/'场景.json')
    require(scene_map['maps'][s]==layout,'layout drift')
    event=scene_map['events'][s] if root.name=='后向' else None
    history={}
    room=scene.Room(layout)
    class Rig(ex.sim.Sensors):
        def update(self,t,w,*args,**kwargs):
            if t>=-20:
                history[t]=w.data.qpos[:7].copy()
                history.pop(t-40,None)
            return super().update(t,w,*args,**kwargs)
    def renderer(c,arm,cache):
        old=record.original(c,arm,cache)
        require(arm=='lookout' and c['shade']==-1,'unexpected mask')
        def packet(origin,start,t,q,last,cam,rng):
            # Preserve inherited warm-up, non-exposure RNG draws and exact arrival model.
            if t<0 or t%100:return old(origin,start,t,q,last,cam,rng)
            stamp=t-4*cam
            pose=world.pose_at(history[t-20],history[t],cam)
            target=world.marker(event,stamp) if event else driver.cross(c,origin,stamp-start if origin is not None else -9999)
            im=Image.fromarray(room.frame(pose,cam,target))
            raw=driver.sight.interpret(im)
            vote=driver.classify(im,raw)
            cache.append((t,cam,raw,vote,im))
            return vote,rng.randint(4,59),im
        return packet
    with patch.object(ex.sim,'Sensors',Rig),patch.object(driver,'packets',renderer):
        return source(args)

def invoke(root,n,spec):
    require(spec['sensor']==inputs() and spec['group'] in GROUPS,'unfrozen')
    scene.compile_rays()
    with patch.object(ex,'one',one):final.invoke(root,n,spec)
    require(spec['sensor']==inputs(),'sensor changed')

if __name__=='__main__':
    dest=Path(sys.argv[1])
    spec=plan(dest.name)
    if len(sys.argv)>3:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sys.argv[3:]]
        require(len(spec['jobs'])==len(sys.argv)-3,'sites')
    invoke(dest,int(sys.argv[2]),spec)
