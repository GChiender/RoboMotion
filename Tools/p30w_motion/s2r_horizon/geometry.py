"""Generate held-out layouts from static geometry alone, before any rollouts."""
from math import dist
import random
from patrol30.route import clear
from s2r_mission.branch import sim,g,require
LABELS=['支架备料区','回折展廊','双排封装站','设备保养间','交错仓廊','多柱大厅']
DETAILS=['绕过分隔支架','从两侧墙板交替绕行','双排岛形工位','围绕折角操作台','通过错开门洞','避开六个离散立柱']
FRESH=tuple('P'+str(i) for i in range(121,145))


def draw(i,r):
    # Units are 20 cm, obstacles have min 2 m passage to outside walls unless joined.
    a,b=r.randrange(46,56),r.randrange(40,50)
    x,y=a//2+r.randint(-3,3),b//2+r.randint(-3,3)
    z=r.randint(3,6)
    tasks=[(r.randint(5,8),r.randint(5,9)),(r.randint(a-9,a-5),r.randint(5,8)),
           (r.randint(a-9,a-5),r.randint(b-9,b-5)),(r.randint(5,8),r.randint(b-9,b-5))]
    # Put one endpoint on a middle wall, keep two diagonals in the itinerary.
    side=r.choice([0,1,2,3])
    tasks[side]=[(x,5),(a-5,y),(x,b-5),(5,y)][side]
    order=r.choice([[0,2,1,3],[1,3,2,0],[3,1,2,0],[2,0,3,1]])
    points=[[v/5 for v in tasks[t]] for t in order]
    sets=[
      [(x-10,11,x-6,y+3),(x-4,y+6,x+9,y+9),(x+5,8,x+8,y-3)],
      [(x-9,0,x-6,y+z),(x+5,y-z,x+8,b)],
      [(11,y-8,x-3,y-4),(x+4,y-8,a-10,y-4),(11,y+z,x-3,y+z+3),(x+4,y+z,a-10,y+z+3)],
      [(10,y-z,14,y+5),(14,y+2,x+2,y+5),(x+5,y-9,a-10,y-5),(a-14,y-5,a-10,y+5)],
      [(0,y-8,x-z,y-5),(x+6,y-8,a,y-5),(x-6,y+5,a,y+8),(0,y+5,x-16,y+8)],
      [(u,v,u+r.randint(2,4),v+r.randint(2,4)) for u in (11,x-2,a-14) for v in (y-8,y+5)]]
    box=[[*[v/5 for v in rect],r.randint(5,11)/5] for rect in sets[i]]
    size=[a/5,b/5]
    return dict(size=size,start=points[0],points=points[1:],boxes=box,hash=g.footprint(size,box))


def plan(scene):
    counts,tasks=sim.gc.plan(scene)
    route=[scene['start']]+[q[1] for q in tasks if not q[-1]]
    if not (sum(counts)+3==len(tasks) and 17<=len(tasks)<=42 and dist(route[-1],route[0])<1e-10
            and all(clear(scene,a,b) for a,b in zip(route,route[1:]))):return None
    stops=[scene['start'],*scene['points'],scene['start']]
    blocked=sum(not clear(scene,p,q) for p,q in zip(stops,stops[1:]))
    if blocked<2:return None
    return len(tasks),blocked


def extend(old):
    r=random.Random(121244)
    hashes={g.footprint(a['size'],a['boxes']) for a in old.values()}
    maps=dict(old)
    require(len(hashes)==len(old)==100,'frozen source')
    records=[]
    for j,site in enumerate(FRESH):
        i=j%6
        for trial in range(100):
            new=draw(i,r)
            if new['hash'] in hashes:continue
            new.update(id=site,name=LABELS[i],family=LABELS[i],label=LABELS[i]+str(1+j//6),challenge=DETAILS[i])
            try:ret=plan(new)
            except (AssertionError,ValueError,RuntimeError):continue
            if ret is None:continue
            maps[site]=new
            hashes.add(new['hash'])
            records.append(dict(site=site,group=LABELS[i],draws=trial+1,tasks=ret[0],blocked_direct=ret[1],shape=new['hash']))
            break
        else:raise ValueError('static planning failed '+site)
    require(len(hashes)==124 and len(maps)==124,'layout inventory')
    return maps,records
