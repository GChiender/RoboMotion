"""Frozen local map bank for paired final approaches."""
from pathlib import Path
from s2r_foresight.rooms import geom,world,identify,load,write,sha,require
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_station/main'
from copy import deepcopy
from math import dist,atan2
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import sqlite3,hashlib,sys
from s2r_foresight import rooms as old,predict
from s2r_lighting.scene import compile_rays

BANK=HERE/'布局冻结.json'
DATABASE='2e5d036efe1d992c51afb0558d2fae9c7a5b233719eaf9b1c62d9e82f354b354'
CABINETS=[
 ('三组矮柜',[(63,14,72,17),(66,26,77,30),(63,38,74,41)]),
 ('等距侧柜',[(62,13,73,17),(66,26,77,30),(63,39,74,43)]),
 ('分段内柜',[(62,14,74,18),(66,25,77,29),(62,37,68,40),(68,37,74,41)]),
 ('背靠背侧柜',[(62,14,67,20),(70,25,77,30),(64,36,72,41)])]

def extend(m,c):
    require(c.get('status')=='SIMULATE' and c.get('reservation')==geom.area(True)
        and geom.planner.allowed(m,c['reservation'],c['legs']),'invalid baseline')
    out=deepcopy(c)
    leg=out['legs'][2]
    require(len(leg)>=2,'no final approach')
    a,b=leg[-2:]
    p=[round(x+(x-y)/3,10) for x,y in zip(a,b,strict=True)]
    leg[-2]=p
    require(abs(dist(p,b)-4*dist(a,b)/3)<1.e-8 and
        abs(atan2(b[1]-p[1],b[0]-p[0])-atan2(b[1]-a[1],b[0]-a[0]))<1.e-8
        and geom.planner.allowed(m,c['reservation'],out['legs']),'invalid extension')
    return out

def build_one(n):
    i,j=divmod(n,8)
    s='K'+str(601+n)
    name,center=old.previous.CENTER[j]
    east,extra=CABINETS[i]
    side=(n+i+j//2)%2
    a,b,h=14+(j+i)%4,29+(i+3*j)%5,12+(j*3+i)%5
    q=(a,0,b,h) if side else (a,56-h,b,56)
    boxes=[[l/5,d/5,r/5,u/5,(7+(n+3*k)%6)/5] for k,(l,d,r,u) in enumerate(center+extra+[q])]
    label=name+' · '+east
    size=[18.,11.2]
    m=dict(id=s,name=label,label=label,family=name,size=size,start=geom.HOME,boxes=boxes,
        challenge='第三站从右下侧直线入站',duplicate='',hash=geom.wall_hash(size,boxes),
        occupied_m2=sum((r-l)*(u-d) for l,d,r,u,h in boxes))
    require(world.maps.separate(boxes),'collision')
    for step in range(24):
        low=[[12.2,1.2],[12.4,1.2],[13.4,1.2]][step%3]
        end=[(15.6,10.),(15.8,10.),(15.4,10.),(15.6,9.8)][i]
        m['points']=[[7.2+.2*((j+2*i)%4),4.4+.4*((n*3+i+1+step//3)%7)],low,list(end)]
        if min(geom.route.clearance(m,p) for p in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if not legs or dist(m['start'],legs[0][0])<1.5:continue
        direction=1 if legs[0][0][1]>5.6 else -1
        dx=.149+.0059*((n*17+3)%32)
        legs[0][:0]=[[1.8+.3*dx,5.6+direction*.3],[1.8+dx,5.6+direction]]
        legs[-1][-2]=[1.2,5.6]
        leg=legs[2]
        if len(leg)<4:continue
        leg[-3]=[16.2,6.9]
        leg[-2]=[16.2,round(end[1]-1.2,2)]
        c=dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
        try:new=extend(m,c)
        except ValueError:continue
        if any(predict.suggest(m,v)['action']!='ORIGINAL' for v in [c,new]):continue
        late=11600+int(hashlib.sha256(('third/v1/'+s).encode()).hexdigest()[:8],16)%1350
        r=dict(site=s,family=name,east=east,label=label,**identify(m),choice=step,late=late,
            kind='avoid_right' if direction>0 else 'avoid_left',steps=3+sum(map(len,legs)),
            short_m=dist(*c['legs'][2][-2:]),long_m=dist(*new['legs'][2][-2:]))
        return m,c,new,r
    raise ValueError(s+' no pair')

def versions():
    return {p.name:sha(p) for p in [Path(__file__),HERE/'plan.md',old.HERE.parent/'SHA256SUMS']}
def validate(b):
    require(b['device'] is False and b['versions']==versions() and
        sha(old.HERE/'巡检.sqlite3')==DATABASE,'provenance')
    with closing(sqlite3.connect((old.HERE/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as cx:
        prev=list(cx.execute('SELECT site,grid_cm,shape_sha256 FROM foresight_worlds'))
    ids=['K'+str(601+j) for j in range(32)]
    require(len(prev)==468 and [r['site'] for r in b['table']]==ids and all(sorted(b[k])==ids
        for k in ('maps','closures','extended')),'roster')
    for j,k in enumerate(('site','grid_cm','shape_sha256')):
        require(len({r[k] for r in b['table']}|{r[j] for r in prev})==500,'duplicate '+k)
    for row in b['table']:
        s=row['site'];m=b['maps'][s];c=b['closures'][s]
        require(m['id']==s and all(row[k]==v for k,v in identify(m).items())
            and extend(m,c)==b['extended'][s],'route')
    return b

def build(n):
    compile_rays()
    with ProcessPoolExecutor(n) as pool:parts=list(pool.map(build_one,range(32)))
    return validate(dict(device=False,versions=versions(),table=[v[-1] for v in parts],
        **{k:{m[0]['id']:m[i] for m in parts} for i,k in enumerate(['maps','closures','extended'])}))

if __name__=='__main__':
    b=build(int(sys.argv[1]))
    if not BANK.exists():write(BANK,b)
    require(load(BANK)==b,'room drift')
    print('MATCH 500',sha(BANK))
