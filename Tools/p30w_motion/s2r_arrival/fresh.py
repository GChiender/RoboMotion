"""New static layouts, same itinerary on a level floor and inclined floor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
import sys,random
from s2r_frontier import map_build as gen,map_verify as check
from . import batch as b,after
from .batch import m,require,csv_out,train
PLAN=train.PLAN.with_name('fresh.md')
VERSIONS=('baseline','predict','hold')
SURFACES=('W','DW')

def layouts(maps):
    rng=random.Random(2026121204)
    used={check.normalized(s) for s in maps.values()}
    hashes={s['hash'] for s in maps.values()}
    out={};summary=[];tasks=[]
    families=['陶瓷周转','仪表装配','小件分拣','洁具包装']
    for n in range(300):
        j=len(out)
        name='K'+str(201+j)
        count=3+j%4
        boxes=[]
        for _ in range(80):
            w=rng.randint(3,9);h=rng.randint(3,11)
            x=rng.randint(8,37-w);y=rng.randint(8,32-h)
            if all(x+w<=a or x>=c or y+h<=u or y>=v for a,u,c,v,_ in boxes):
                boxes.append((x,y,x+w,y+h,rng.randint(5,11)))
            if len(boxes)==count:break
        if len(boxes)<count:continue
        family=families[j//3];label=family+['东间','中间','西间'][j%3]
        size=[9,8];solids=list(map(gen.metric,boxes))
        key=gen.footprint(size,solids)
        scene=dict(id=name,name=label,label=label,family=family,challenge='绕过多组错位设备，复核三站并返航',
                   size=size,boxes=solids,duplicate='',occupied_m2=sum((c-a)*(v-u) for a,u,c,v,z in boxes)/25,hash=key)
        shape=check.normalized(scene)
        if key in hashes or shape in used:continue
        for coords in gen.candidates(j+2):
            if min(gen.clearance(scene,p) for p in coords)<.95:continue
            scene.update(start=coords[0],points=coords[1:])
            try:score=gen.assess(scene)
            except ValueError as e:
                if str(e)!='no route':raise
                continue
            if score['blocked']>=2 and 14<=score['tasks']<=30 and score['length_m']<=32:
                head,rows=check.inspect_scene(name,scene)
                out[name]=scene;hashes.add(key);used.add(shape)
                summary.append(head);tasks.extend(rows);break
        if len(out)==12:break
    require(len(out)==12 and len(hashes)==168,'new sites')
    return out,summary,tasks

def setup(o,trained):
    maps,model,meta=b.run.setup(o)
    fresh,rows,tasks=layouts(maps)
    new=train.load(trained)
    grid=[[s,v,q] for s in fresh for q in SURFACES for v in VERSIONS]
    require(len(grid)==72,'plan')
    files=[Path(a.__file__) for a in (gen,check,b,b.run,b.forecast)]+after.dependencies('hold')+[Path(__file__),PLAN]
    cfg=dict(plan=grid,sites=fresh,cohort='geometry only',meta=meta,offline=True,
             forecast=m.sha(trained/'训练.json'),sources={f.name:m.sha(f) for f in files})
    return model,new,cfg,rows,tasks

def task(job):
    o,out,model,new,margin,s,variant,surface=job
    root=out/surface/variant
    with ExitStack() as stack:
        if variant!='baseline':b.switches(stack,variant,new)
        old=m.routes.old.run
        def route(job):
            require(job[3]=='DW','terrain key')
            return old((*job[:3],surface,*job[4:]))
        stack.enter_context(patch.object(m.routes.old,'run',route))
        rec=b.run.execute((o,root,model,margin,s,'sr9'))
    row=rec['item']['entry']['row']
    require(row['surface']==surface,'different surface')
    m.write(root/(s+'.json'),rec)
    print('trial',s,surface,variant,row['reason'],flush=True)
    return rec

def launch(o,trained,out,workers):
    model,new,cfg,rows,tasks=setup(o,trained)
    require(1<=workers<=20,'limit')
    out.mkdir()
    m.write(out/'设计.json',cfg)
    csv_out(out/'布局.csv',rows);csv_out(out/'分段.csv',tasks)
    for surface in SURFACES:
        for v in VERSIONS:
            root=out/surface/v
            b.run.prepare(root,cfg['sites'])
            if surface!='DW':(root/'sync100/late/45/normal/normal/bounded'/surface/'ramp').mkdir(parents=True)
    with ProcessPoolExecutor(workers) as p:
        trials=list(p.map(task,[(o,out,model,new,cfg['meta']['margin'],*case) for case in cfg['plan']]))
    m.write(out/'完成.json',trials)
if __name__=='__main__':launch(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
