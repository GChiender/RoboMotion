"""Map generation, swept-area and baseline plans. Geometry only."""
import math,sys
from pathlib import Path
from s2r_refuge import layout_bank as bank,planner
from s2r_frontier.map_verify import normalized,segment_margin
from s2r_recovery.layouts import footprint
from s2r_rgb.maps import footprint as wall_hash
from s2r_passage import study
from s2r_passage.aim_route import proposal
from s2r_detour.score import read
from patrol30 import route
from . import __file__ as base
HOME=[1.8,5.6]
STAGE=[.8,5.6]
HERE=Path(base).resolve().parents[3]/'unit_tests/task_p30w_s2r_sweep/main'
SITES=tuple('S'+str(i) for i in range(601,633))
X=4.6
require=study.require


def area(wide):
    return [3.,2.,6.2,9.2,1.] if wide else [4.2,3.4,5.,7.8,1.]


def route_for(s,wide):
    z=area(wide)
    overlay=planner.marked(s,z)
    try:
        path=route.itinerary(dict(overlay,points=s['points']+[STAGE]))
        legs=[proposal(overlay,v)[0] for v in path[:3]]+[path[-2]+path[-1]]
    except ValueError:
        return None
    require(math.dist(legs[-1][-2],STAGE)<1e-9 and math.dist(legs[-1][-1],HOME)<1e-9,"endpoints")
    legs[-1][-2:]=[STAGE,HOME]
    if not planner.allowed(s,z,legs):return None
    require(legs[-1][-2:]==[STAGE,HOME],'final bearing')
    return legs


def geometry(n):
    j=n%16
    family,label,units=bank.DESIGNS[j]
    screen=[(a+19,b+8,c+19,d+8) for a,b,c,d in units]
    # Two sets of barriers. In the second set the aisle also has a detached inspection island.
    high=(n//2+j)%2
    if n>=16:
        screen.append((56+j%3,22+j%4,59+j%3,28+j%4))
    width=14.
    size=[width,11.2]
    L=16-(j%3);R=29+(j%4);H=12+(j%5)
    screen.append((L,56-H,R,56) if high else (L,0,R,H))
    if n>=16:
        screen.append((10,42,13,46) if high else (10,10,13,14))
    boxes=[[a/5,b/5,c/5,d/5,(7+(i+j)%5)/5] for i,(a,b,c,d) in enumerate(screen)]
    label+=('外置巡检岛' if n>=16 else '单侧隔墙')+('南绕' if high else '北绕')
    return dict(id=SITES[n],name=label,label=label,family=family,size=size,start=HOME,boxes=boxes,
        challenge='避开横穿通道，访问三站，从西侧归位',occupied_m2=sum((c-a)*(d-b) for a,b,c,d in screen)/25,
        hash=wall_hash(size,boxes),duplicate='')


def scene(n):
    m=geometry(n)
    # Candidate stations are screened without using physics, elapsed times or outcomes.
    require(route.clear(m,[X,3.6],[X,7.6],.14),'target space')
    for i in range(12):
        j=(n*7+i)%12
        top=[[12.6,10.],[11.8,10.],[10.4,10.],[10.,10.2]][j//3]
        low=[[12.6,1.2],[11.8,1.],[10.,1.2]][j%3]
        right=[top,low] if n%2 else [low,top]
        s=dict(m,points=[[7.6,5.6],*right])
        if min(route.clearance(s,p) for p in s['points'])<.95:continue
        paths=[route_for(s,mode) for mode in [False,True]]
        if any(not v for v in paths):continue
        return s,i,paths
    raise ValueError('no valid station triple '+SITES[n])


def maps():
    return {s:scene(n) for n,s in enumerate(SITES)}


def validate():
    old=study.load(study.OLD/'layout/正式/地图.json')
    grids,shapes=bank.baseline()
    grids.update(footprint(s) for s in old.values())
    shapes.update(normalized(s) for s in old.values())
    require(len(grids)==256,'existing catalog')
    rows=[];steps=[]
    for site,(s,choice,paths) in maps().items():
        grid=footprint(s)
        desc=normalized(s)
        require(grid not in grids and desc not in shapes,'duplicate '+site)
        grids.add(grid);shapes.add(desc)
        for i,box in enumerate(s['boxes']):
            a,b,c,d,_=box
            for l,u,r,v,_ in s['boxes'][i+1:]:
                require(max(a,l)>=min(c,r) or max(b,u)>=min(d,v),'overlap '+site)
        row=dict(site=site,label=s['label'],family=s['family'],grid_cm=grid,choice=choice,
               cohort='development' if int(site[1:])<=616 else 'islands',wall=s['hash'])
        for mode,legs in enumerate(paths):
            arm=['standard','buffer'][mode]
            part=bank.path_rows(planner.marked(s,area(mode)),legs,arm)
            require(part[-1]['x1']==HOME[0] and abs(part[-1]['turn_deg'])<=180 and part[-1]['y1']==HOME[1],'dock')
            steps.extend(part)
            row[arm+'_m']=sum(r['length_m'] for r in part)
            row[arm+'_tasks']=len(part)+3
            row[arm+'_longest']=max(r['estimated_s'] for r in part)
        rows.append(row)
    require(len(grids)==288,'unique cm grids')
    return rows,steps


if __name__=='__main__':
    rows,steps=validate()
    from s2r_passage.audit import save
    dest=Path(sys.argv[1]);dest.mkdir()
    save(dest,'布局',rows);save(dest,'分段',steps)
    study.write(dest/'地图.json',{s:v[0] for s,v in maps().items()})
    print(len(rows),len(steps),max(r['buffer_longest'] for r in rows))
