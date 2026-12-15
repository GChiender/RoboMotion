"""Additional offline observation only while the graph has no clearance credit."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_async import preflight
from s2r_rgb.inputs import sha,write,require
from . import edge,simulate as sim

def observe(t,since,stamp,active,prior,healthy,blocked,stopped,clear,rgb,age,now):
    return (active is True and blocked is True and prior is None and healthy is True and
        clear is True and stopped is True and rgb is True and now==t and
        type(since) is int and 100<=t-since<200 and type(stamp) is int and 0<=t-stamp<=100
        and type(age) in (int,float) and 0<=age<=230)

def job(args):
    dest,_,_,s,mode=args
    readings=[]
    class Graph(preflight.Startup):
        def tick(self,t,stopped,**kw):
            z=self.run
            p=z.monitor
            cam=z.camera
            gate=self.state['guard']
            granted=False
            if t>0 and not kw['clearance_confirmed'] and p.since is not None:
                event=dict(t=t,now=p.last,since=p.since,stamp=cam.extra.stamp,prior=gate.get('clear_since'),
                    active=bool(self.state.get('suspended') and gate['blocked']),blocked=p.blocked,
                    stopped=bool(stopped and p.stop),healthy=not p.fault and p.connected and not kw['done'],
                    clear=bool(cam.clear and p.clearance and not kw['occupied']),rgb=bool(not cam.visual['block']
                           and not cam.visual['fault'] and not cam.visual['unknown'] and not cam.visual['alarm']),
                    age=cam.visual['age_ms'])
                granted=observe(**event)
                readings.append(dict(**event,submitted=granted))
                if granted:kw['clearance_confirmed']=True
            result=super().tick(t,stopped,**kw)
            if granted:
                require(not result['permit'] and result['status']=='HOLD' and self.state['guard']['clear_since']==t,'credit')
                result['new_clear_observation_ms']=t
            return result
    with patch.object(preflight,'Startup',Graph):
        item=edge.execute(args)
    write(dest/mode/(s+'-samples.json'),readings)
    return item

def launch(dest,n):
    maps,model,meta=edge.config()
    jobs=[(s,'alert') for s in sorted(maps)]
    dest.mkdir()
    paths=[Path(__file__),Path(edge.__file__),Path(sim.__file__),Path(sim.delivery.__file__),sim.TEST/'recheck.md']
    write(dest/'设计.json',dict(jobs=jobs,maps=maps,model=meta,files={p.name:sha(p) for p in paths}))
    sim.tx.prepare(dest/'alert',maps)
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(job,[(dest,model,meta['margin'],*k) for k in jobs]))
    write(dest/'运行.json',data)
    print('finished',len(data))
if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
