"""Additional simulated range veto, independent of detector classification."""
from pathlib import Path
import sys,math
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from . import simulate as sim
from s2r_jointloop import sight
from s2r_rgb.inputs import require,write,sha

MODES=('queued','alert','wide')
def warning(pose,point):
    if point is None:return True
    a,b=sight.coords(pose,point)
    return not (-.4<=round(a,2)<=1.9 and abs(round(b,2))<=.96)

def target(site):
    j=int(site[1:])-201
    def crossing(origin,age):
        age-=20*(j%5)
        if origin is None or age<0 or age>=5500 or 2200<=age<3300:return None
        x,y,h=origin
        r=sim.design(site)['distance_cm']/100
        b=(1 if j%2==0 else -1)*(1 if age<2200 else -1)*(age%3300-(1100 if j<8 else 720))*.001
        return x+r*math.cos(h)-b*math.sin(h),y+r*math.sin(h)+b*math.cos(h)
    return crossing

def execute(job):
    dest,model,margin,s,mode=job
    with patch.object(sim,'target',target),patch.object(sight,'observe',warning if mode=='wide' else sight.observe):
        root=dest if mode!='wide' else dest/'wide'
        return sim.execute((root,model,margin,s,'alert' if mode=='wide' else mode))

def config():
    _,model,meta=sim.config()
    ka=sim.O/'视觉/停车航向01'
    from s2r_arrival import fresh
    maps=sim.tx.m.load(ka/'双地面/设计.json')['sites']
    require(fresh.setup(sim.O,ka/'训练')[2]['sites']==maps,'geometry')
    return maps,model,meta

def folder(dest,mode):return dest/mode if mode!='wide' else dest/'wide/alert'

def launch(dest,n):
    maps,model,meta=config()
    jobs=[(s,r) for s in sorted(maps) for r in MODES]
    dest.mkdir()
    sources=[Path(__file__),Path(sim.__file__),Path(sim.delivery.__file__),sim.TEST/'extension.md',sim.TEST/'plan.md']
    write(dest/'设计.json',dict(jobs=jobs,maps=maps,model=meta,files={p.name:sha(p) for p in sources}))
    for r in MODES:sim.tx.prepare(folder(dest,r),maps)
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(execute,[(dest,model,meta['margin'],s,r) for s,r in jobs]))
    write(dest/'运行.json',data)
    print('finished',len(data))

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
