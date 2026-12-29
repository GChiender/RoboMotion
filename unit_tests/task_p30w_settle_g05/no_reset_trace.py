"""Locate first drift and contact change before a failed raw return, using original histories."""
from measure import ROOT,tl,sim
from check_grid import warm
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from core_v01.controller import REF,SIDE,FORE
from carry import Live
from reentry import Recover
from suspension import Suspension
from settle import Transfer

def group(job):
    out,cls,n,g=job
    Suspension.variant='live-full';Recover.strategy='all-full'
    actions=[-1.3]*n+[0.]*g+[-1.3]*150+[0.]*75
    w=warm(.9,actions[:n-10],cls)
    r=sim.Recorder(w,10+g+225)
    logs=[]; status='ok'
    for i,v in enumerate(actions[n-10:]):
        t=i-10-g
        try:r.tick(v,t>=150)
        except (ValueError,KeyError,AssertionError) as e:
            status=repr(e)
            break
        c=w.controller
        f=r.normal[(i*40):((i+1)*40)].mean(axis=0)
        p=w.data.qpos;u=w.data.qvel
        logs.append(dict(name=cls.__name__,n=n,gap=g,tick=t,phase=c.phase,scale=c.scale,anchor=c.anchor,arm=c.active,blend=c.blend,clock=c.angle,integral=c.integral,
            req=v,rate=c.velocity[2],wz=u[5],wx=u[3],wy=u[4],z=p[2],dz=u[2],x=u[0],y=u[1],roll=-w.gravity()[1],pitch=w.gravity()[0],tilt=np.degrees(np.arccos(np.clip(-w.gravity()[2],-1.,1.))),
            hip=FORE@(w.q_sample[:4]-REF)/4,side=SIDE@(w.q_sample[:4]-REF)/4,target=FORE@(w.mit[:4,0]-REF)/4,
            wheel=-SIDE @ w.mit[12:,1]/4,clip=w.saturation.sum(),fl=f[0],fr=f[1],rl=f[2],rr=f[3]))
    tl.table(out/f'{cls.__name__}_{n}_{g}.csv',logs)
    return dict(name=cls.__name__,n=n,g=g,status=status,last=t,clip=w.saturation.sum(),**{q:max(abs(d[q])for d in logs)for q in ('tilt','wx','wy','wz','dz')},
                saturated=next((d['tick']for d in logs if d['clip']),None),tilted=next((d['tick']for d in logs if d['tilt']>10.),None))

if __name__=='__main__':
    out=ROOT/sys.argv[1];out.mkdir()
    keys=[(out,cls,n,g)for cls in (Transfer,Live,Suspension,Recover) for n,g in ((150,2),(155,2),(155,3),(155,4),(170,3),(170,4))]
    with ProcessPoolExecutor(9)as p:rr=list(p.map(group,keys))
    tl.table(out/'history.csv',rr)
