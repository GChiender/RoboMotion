"""Novel floor plans in the same indoor domain. Geometry and kinematics only."""
import hashlib,json,math,sqlite3,sys
from pathlib import Path
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from s2r_station.rooms import geom,world,identify,load,write,require,sha
from s2r_impulse.context import HERE as OLD
HERE=OLD.parents[1]/'task_p30w_s2r_newaisle/main'
BANK=HERE/'新布局.json'
DBPIN='ede884b5a0d9fea13ce5041f3de9b8454605fb3850b0534f29ecbaf4e19ed065'
PREV='afcc3de835ceae4c62f6cad8bc6aaa70685d45bd21e58091075d9c232fa11e67'
IDS=tuple('V'+str(701+n) for n in range(32))
ARMS=('0','4','5.5')
# 20 cm grid. Protrusions end in separate solids so that visibility and clearance change.
CORE=[
 ('错口风道',[(45,14,48,34),(48,31,54,34),(54,22,58,42)]),
 ('叉形工位',[(45,18,59,21),(48,21,51,33),(54,21,57,37)]),
 ('双端横台',[(46,15,54,19),(49,19,53,36),(48,36,59,40)]),
 ('分列基座',[(45,14,49,20),(55,18,59,26),(46,27,51,36),(54,33,58,41)]),
 ('外凸检修间',[(45,19,53,34),(53,24,59,30),(47,34,50,41)]),
 ('弯折管廊',[(46,16,50,29),(50,25,57,29),(54,29,57,36),(49,36,57,40)]),
 ('对角泵组',[(45,16,52,23),(52,30,59,39),(46,34,49,40),(55,16,58,20)]),
 ('带缺口屏障',[(45,16,59,20),(46,21,49,31),(52,33,55,41),(55,37,59,41)])]
WING=[
 ('回形边柜',[(64,14,68,39),(68,14,77,18),(68,35,77,39),(73,23,77,30)]),
 ('偏置立柱',[(64,13,68,22),(72,17,77,25),(64,30,68,41),(74,35,79,40)]),
 ('并排换热器',[(64,16,68,37),(72,18,75,40),(75,33,79,40)]),
 ('中间隔断',[(64,13,74,18),(64,24,80,29),(67,36,77,41)])]
def roster(n):
    if type(n)!=int or n not in range(32):raise ValueError('index')
    i,j=divmod(n,8)
    return IDS[n],j,i,('hybrid','gpt')[(i+j//2)%2]
def unique(rows):
    if not rows or any(len(set(x))!=len(rows) for x in zip(*rows,strict=True)):raise ValueError('duplicate layout')
    return True
def allowed(m,c):
    return (c['reservation']==geom.area(True) and c['status']=='SIMULATE'
        and len(m['points'])==3 and min(geom.route.clearance(m,p) for p in m['points'])>=.95
        and geom.planner.allowed(m,c['reservation'],c['legs']))
def one(n):
    s,j,i,mode=roster(n)
    name,core=CORE[j]
    side,wing=WING[i]
    upper=(j+i)%2==0
    a,b,h=14+(j+i)%4,29+(j*3+i)%5,12+(i+j*2)%5
    block=(a,56-h,b,56) if upper else (a,0,b,h)
    boxes=[[l/5,d/5,r/5,u/5,(6+(n+5*k)%8)/5] for k,(l,d,r,u) in enumerate(core+wing+[block])]
    label=name+' · '+side
    size=[18.+i*.4,11.2]
    m=dict(id=s,name=label,label=label,family=name,size=size,start=geom.HOME,boxes=boxes,
        challenge='绕开横穿区，到三站取证后向西返回',duplicate='',hash=geom.wall_hash(size,boxes),
        occupied_m2=sum((r-l)*(u-d) for l,d,r,u,h in boxes))
    require(world.maps.separate(boxes),'collision')
    for step in range(64):
        low=[round(12.6+.4*((j+step)%4),1),1.2]
        top=[round(15.+.4*((i+j+step//4)%4),1),10.]
        reverse=(j//2+i//2)%2
        m['points']=[[round(7.2+.2*((j+2*i)%4),1),round(4.4+.4*((n*3+i+step//16)%7),1)],
                     *([top,low] if reverse else [low,top])]
        if min(geom.route.clearance(m,p) for p in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if not legs or math.dist(m['start'],legs[0][0])<1.5:continue
        direction=1 if legs[0][0][1]>5.6 else -1
        dx=.151+.0057*((n*11+7)%32)
        legs[0][:0]=[[1.8+.3*dx,5.6+direction*.3],[1.8+dx,5.6+direction]]
        legs[-1][-2]=[1.2,5.6]
        c=dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
        if not allowed(m,c):continue
        late=11600+int(hashlib.sha256(('aisle/v1/'+s).encode()).hexdigest()[:8],16)%1350
        row=dict(site=s,family=name,east=side,label=label,**identify(m),choice=step,late=late,
                 kind='avoid_right' if direction>0 else 'avoid_left',steps=3+sum(map(len,legs)),
                 mode=mode,order='north' if reverse else 'south',width_m=size[0],boxes=len(boxes))
        return m,c,row
    raise ValueError(s+' inaccessible')
def versions():
    from s2r_station import run,contact
    from s2r_impulse import routes
    from s2r_driveclock import patrol
    from s2r_waitstation import scene,loop
    return {str(p.relative_to(HERE.parents[2])):sha(p) for p in [Path(__file__),HERE/'plan.md',
        Path(__file__).with_name('trial.py'),*(Path(z.__file__) for z in (scene,loop,contact,run,routes,patrol))]}
def build(workers):
    require(sha(OLD.parent/'SHA256SUMS')==PREV and sha(OLD/'巡检.sqlite3')==DBPIN,'prior catalogue')
    with closing(sqlite3.connect((OLD/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        old=db.execute('SELECT site,grid_cm,shape_sha256 FROM station_worlds').fetchall()
    require(len(old)==500,'catalog')
    with ProcessPoolExecutor(workers) as pool:items=list(pool.map(one,range(32)))
    rows=[v[2] for v in items]
    unique(old+[(r['site'],r['grid_cm'],r['shape_sha256']) for r in rows])
    unique([(json.dumps(m['points']),json.dumps(c['legs'])) for m,c,r in items])
    return dict(device=False,versions=versions(),table=rows,maps={m['id']:m for m,c,r in items},
        closures={m['id']:c for m,c,r in items},reference=PREV,prior_db=DBPIN,arms=list(ARMS))
if __name__=='__main__':
    b=build(int(sys.argv[1]))
    if not BANK.exists():write(BANK,b)
    require(load(BANK)==b,'changed bank')
    print('MATCH',len(b['table']),sha(BANK))
