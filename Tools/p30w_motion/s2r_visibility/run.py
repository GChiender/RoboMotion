"""New geometry and delayed observers. No hardware command bindings."""
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import sys,json
import numpy as np
from . import rooms, edges, fixture
from s2r_recovery import simulate as sim,edge,recheck
from s2r_rgb.inputs import require,write,sha
from s2r_jointloop import sight

MAP='6f1f8cfd0f7bb21f03a00c604da4b0ee4d743738fcb5d13e65e1393df419e107'
MODES=['base','mask']

def plan(src):
    sim.route.mission.offline()
    path=src/'地图.json'
    require(sha(path)==MAP,'map')
    maps=json.loads(path.read_text())
    _,model,meta=sim.config()
    tests=[[k,variant] for k in maps for variant in MODES]
    files=[Path(p.__file__) for p in (sim,edge,recheck,sight,fixture,edges,rooms,sim.delivery,sim.route,sim.tx)]
    files.extend([Path(__file__),rooms.TEST/'plan.md'])
    cfg=dict(sha={p.name:sha(p) for p in files},maps=maps,model=meta,settings=[36,80],
             scenario={k:fixture.config(k) for k in maps},source=sim.route.MANIFEST,jobs=tests)
    return cfg,model

def job(args):
    dest,model,margin,site,variant=args
    data=[]
    c=fixture.config(site)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sim.route.PROFILES,goal=(36,80)))
        stack.enter_context(patch.object(sight,'packet',fixture.packets(c,variant,data)))
        stack.enter_context(patch.object(edge,'target',lambda name:lambda origin,age:fixture.cross(c,origin,age)))
        result=recheck.job((dest/variant,model,margin,site,'alert'))
    folder=dest/variant/'alert'
    camera=folder/(site+'-rgb.npz')
    with camera.open('xb') as fp:
        np.savez_compressed(fp,clock=np.array([v[:4] for v in data],dtype='int64').reshape(-1,4),
           rgb=np.asarray([np.asarray(v[4]) for v in data],dtype='uint8').reshape(-1,54,96,3))
    record=dict(site=site,variant=variant,trace=result['item']['item']['entry']['row']['trace'],
                exposure=sha(camera),samples=sha(folder/(site+'-samples.json')),result=sha(folder/(site+'.json')))
    write(folder/(site+'-receipt.json'),record)
    return record

def launch(src,dest,n):
    cfg,model=plan(src)
    dest.mkdir()
    write(dest/'冻结.json',cfg)
    for arm in MODES:sim.tx.prepare(dest/arm/'alert',cfg['maps'])
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(job,[(dest,model,cfg['model']['margin'],*j) for j in cfg['jobs']]))
    write(dest/'回执.json',results)
    print(len(results),'missions')

if __name__=='__main__':launch(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
