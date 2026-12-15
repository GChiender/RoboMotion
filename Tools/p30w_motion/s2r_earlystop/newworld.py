"""Same time intervals for the two synthetic lenses, sector range and roadside depth."""
from contextlib import contextmanager
from unittest.mock import patch
from copy import deepcopy
import math,hashlib,sys,json
from pathlib import Path
from s2r_passage import field
from s2r_impact import spacing
from s2r_crossing.grade import read
from . import trial
from .trial import HERE,sha,run,novel,require
from s2r_reentry import vision

def lateral(side,t,extended,returning):
    if t>=1440 and not (returning and 2540<=t<3980):return None
    return original(side,t,extended)

original=vision.position
truth=spacing.world
@contextmanager
def scene(batch):
    returning=batch.startswith('return_')
    def pos(side,t,extended):return lateral(side,t,extended,returning)
    def cross(c,origin,age):
        if not c['target'] or origin is None:return None
        l=pos(c['side'],age-c['start'],True)
        if l is None:return None
        x,y,h=c['anchor']
        f=c['distance']
        return x+f*math.cos(h)-l*math.sin(h),y+f*math.sin(h)+l*math.cos(h)
    def world(c,t):
        x,y,on=truth(c,t)
        if not returning:on=on&(t-c['start']<1440)
        return x,y,on
    with patch.object(field,'cross',cross),patch.object(vision,'position',pos),patch.object(spacing,'world',world):
        yield

def design():
    ver=run.HERE/'核验/布局.csv'
    atlas=read(novel.ATLAS)+read(ver)
    grids={r['grid_cm'] for r in atlas};shapes={r['shape_sha256'] for r in atlas}
    require(len(grids)==len(shapes)==len(atlas)==360,'original atlas')
    geo=novel.geom
    maps={};closures={};table=[]
    for j in range(8,12):
        m,c=novel.build_map(j)
        s=m['id'];maps[s]=m;closures[s]=c
        trial.short.move(m['start'],c['legs'])
        require(geo.planner.allowed(m,c['reservation'],c['legs']),'blocked')
        digest=hashlib.sha256(json.dumps(geo.normalized(m),default=str,separators=(',',':')).encode()).hexdigest()
        grid=geo.footprint(m)
        require(grid not in grids and digest not in shapes,'repeated geometry')
        grids.add(grid);shapes.add(digest)
        b=hashlib.sha256(('earlystop/v1/'+s).encode()).digest()
        table.append(dict(site=s,family=m['family'],label=m['label'],shape_sha256=digest,grid_cm=grid,
              early=9600+int.from_bytes(b[:2],'big')%1200,late=11500+int.from_bytes(b[2:4],'big')%1550,
              kind='avoid_right' if c['legs'][0][0][1]>5.6 else 'avoid_left'))
    source=novel.matrix.cases()[0]['standard']
    jobs=[];cases={}
    groups=[(w,t,y) for t in ['early','late'] for w in ('return','once') for y in ('direct','forecast')]
    for way,timing,mode in groups+[('empty','clear','forecast')]:
        key=way+'_'+timing+'_'+mode
        d=deepcopy(source)
        cfg=d['cfg'];cfg.update(closures=closures,maps=maps,horizon=20000,conditions={},jobs=[])
        d.update(horizon=20000,tasks=cfg['jobs'])
        for row in table:
            s=row['site']
            k='avoid_clear' if way=='empty' else row['kind']
            c=deepcopy(source['cfg']['conditions'][k]['U801'])
            if c['target']:
                c=novel.flank(maps[s],closures[s]['legs'][0],c,c['side'])
                c.update(start=row[timing]-c['at'],reference=row[timing])
                require(c['start']>=3648,'start clock')
            cfg['conditions'].setdefault(k,{})[s]=c
            require(run.geometry(d,s,k)[0]==bool(c['target']),'occlusion')
            cfg['jobs'].append([s,k,'lookout'])
            jobs.append([key,s,k,mode,50,.55,False])
        cases[key]=d
    return dict(stage='unseen',group='新图',device=False,jobs=jobs,cases=cases,table=table,
              relay=trial.pins(),inputs=run.pins(),formal=trial.formal.sources(),
              map_sources={p.name:sha(p) for p in [Path(__file__),ver,novel.ATLAS,Path(novel.__file__),HERE/'新图计划.md']})

execute=run.one
def one(args):
    with scene(args[-1][0]):return execute(args)

def invoke(root,n,spec):
    with patch.object(run,'one',one):trial.invoke(root,n,spec)
    require(design()['map_sources']==spec['map_sources'],'new maps')

if __name__=='__main__':invoke(Path(sys.argv[1]),int(sys.argv[2]),design())
