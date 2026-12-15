"""One frozen held-out matrix. Only geometry and scheduled inputs differ."""
from pathlib import Path
from copy import deepcopy
from functools import partial
from unittest.mock import patch
from contextlib import contextmanager
import sys,numpy as np
from s2r_jointpatrol.layouts import flank
from s2r_scenecam import world
from s2r_still import experiment as base
from s2r_lighting import run as lit
from .rooms import HERE,require,load,sha,write,validate

BANK=HERE/'地图冻结.json'
FROZEN='9b74577fb7dc1af498ee4465445097493733a768fdd594f5a3a1edf5c7ad76da'
MAIN=HERE/'试验'
EVENTS=HERE/'后向时刻.json'
def rooms():
    require(sha(BANK)==FROZEN,'bank hash')
    return validate(load(BANK))
def events(bank,blank):
    out={}
    for name,m in bank['maps'].items():
        p,=blank.rglob(name+'_sr9_flat_clean/trace.npz')
        out[name]=world.schedule(m,p)
    return dict(maps=bank['maps'],events=out,source=sha(blank/'回执.json'),device=False)

def schedule(blank):
    data=events(rooms(),blank)
    if not EVENTS.exists():write(EVENTS,data)
    require(load(EVENTS)==data,'changed schedule')
    print('rear events',len(data['events']),sha(EVENTS))
def plan(g):
    bank=rooms()
    source=base.plan(g,'combined')
    key=base.GROUPS[g]
    d=deepcopy(source['cases'][key])
    cfg=d['cfg']
    templates=cfg['conditions']
    cfg.update(maps=bank['maps'],closures=bank['closures'],jobs=[],conditions={})
    d['tasks']=cfg['jobs']
    jobs=[]
    for r in bank['table']:
        s=r['site'];m=cfg['maps'][s]
        k=r['kind'] if g=='单穿' else 'avoid_clear'
        c=deepcopy(next(iter(templates[k].values())))
        if c['target']:
            c=flank(m,cfg['closures'][s]['legs'][0],c,c['side'])
            c.update(start=r['late']-c['at'],reference=r['late'])
        cfg['conditions'].setdefault(k,{})[s]=c
        require(base.ex.run.geometry(d,s,k)[0]==bool(c['target']),'clearance '+s)
        jobs.append([key,s,k,'forecast',50,.55,False])
        cfg['jobs'].append([s,k,'lookout'])
    source.update(cases={key:d},programs={key:source['programs'][key]},jobs=jobs)
    source['parent_sensor']=source.pop('sensor')
    source['sensor']=dict(rooms=FROZEN,run=sha(Path(__file__)),world=sha(Path(world.__file__)),
                         controller=sha(base.HERE.parent/'SHA256SUMS'))
    if g=='后向':
        e=load(EVENTS)
        require(e==events(bank,MAIN/'空场'),'rear schedule')
        source['sensor']['events']=sha(EVENTS)
    return source

@contextmanager
def scene(g):
    module=base.upstream
    source=module.load
    known=load(EVENTS if g=='后向' else BANK)
    def read(path):
        return known if path==module.HERE/'场景.json' else source(path)
    with patch.object(module,'load',read):yield

def geometry(model,m):
    dx,dy=m['size']
    boxes=[[-.1,0,0,dy,2.5],[dx,0,dx+.1,dy,2.5],[0,-.1,dx,0,2.5],[0,dy,dx,dy+.1,2.5]]+m['boxes']
    ids=[model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith('room_')]
    require(len(ids)==len(boxes),'geometry count')
    for i,(l,b,r,t,h) in enumerate(boxes):
        obj=model.geom('room_'+str(i))
        np.testing.assert_allclose(np.r_[obj.pos,obj.size],[(l+r)/2,(b+t)/2,h/2,(r-l)/2,(t-b)/2,h/2],atol=1e-10,rtol=0)
        require(int(obj.contype[0])==2 and int(obj.conaffinity[0])==7,'collision filter')
    return len(boxes)
def checked(args):
    s=args[3][1];initial=base.ex.sim.setup;checks=[]
    def setup(m,*a,**kw):
        w,p=initial(m,*a,**kw)
        require(m==args[2]['cfg']['maps'][s],'physical scene')
        checks.append(geometry(w.model,m))
        return w,p
    with patch.object(base.ex.sim,'setup',setup):
        rec=base.run_case(args,'combined')
    require(len(checks)==1,'setup')
    rec['solids']=checks[0]
    return rec
def invoke(root,n,sites=()):
    g=root.name
    spec=plan(g)
    if sites:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sites]
        require(len(spec['jobs'])==len(sites),'unknown or duplicate job')
    with scene(g),patch.object(base.upstream,'source',checked):
        lit.invoke(root,n,spec)
    require(spec['sensor']['run']==sha(Path(__file__)) and sha(BANK)==FROZEN,'drift')

if __name__=='__main__':
    if sys.argv[1]=='schedule':schedule(Path(sys.argv[2]))
    else:invoke(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
