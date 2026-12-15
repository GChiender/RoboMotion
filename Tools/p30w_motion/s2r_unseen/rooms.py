"""Holdout geometry. No motor, image, outcome or rollout inputs."""
import csv,math,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_jointpatrol.layouts import geom,world,require,sha
from s2r_response.context import load,write
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_unseen/main'
ATLAS=HERE.parents[1]/'task_p30w_s2r_jointpatrol/main/环境索引.csv'
ARCHIVE='2c4e5b7f2178ca373e170357fb41a18852dfc677d3d5eab8d7e8fdc671aea91f'
# Each rectangle is 20 cm per cell, with independent heights.
CENTER=[
 ('双立柜',[(46,15,50,24),(52,29,56,40)]),
 ('阶梯料台',[(45,17,49,26),(49,22,54,31),(54,28,58,37)]),
 ('长台横架',[(45,22,58,26),(50,26,53,40)]),
 ('折返线',[(47,16,51,40),(51,16,58,19),(51,37,56,40)]),
 ('中置横梁',[(45,20,48,34),(48,24,55,28),(55,18,58,37)]),
 ('三列料斗',[(45,15,48,24),(50,26,53,38),(55,17,58,26)]),
 ('偏心叠台',[(46,18,51,37),(51,24,56,31),(56,22,58,33)]),
 ('双排错层',[(45,16,54,21),(48,32,57,37),(55,21,58,28)])]
EAST=[
 ('内凹货架',[(63,14,66,37),(66,14,75,18),(66,33,75,37)]),
 ('隔断岛',[(62,22,69,28),(72,12,76,22),(71,31,75,43)]),
 ('斜列墩',[(61,13,65,19),(66,22,70,28),(71,31,75,37),(76,39,79,43)]),
 ('交错通道',[(63,14,75,17),(66,26,78,30),(63,38,73,41)])]
def identify(m):
    shape=hashlib.sha256(json.dumps(geom.normalized(m),default=str,separators=(',',':')).encode()).hexdigest()
    return dict(shape_sha256=shape,grid_cm=geom.footprint(m))

def layout(n):
    if type(n)!=int or not 0<=n<32:raise ValueError('map')
    group,j=divmod(n,8)
    family,main=CENTER[j];wing,right=EAST[group]
    name='Z'+str(401+n)
    high=(n+group+j//2)%2==0
    L=15+(j+group)%3;R=29+(j+group)%4;H=13+(j*3+group)%4
    gate=(L,56-H,R,56) if high else (L,0,R,H)
    boxes=[[a/5,b/5,c/5,d/5,(7+(i+n)%5)/5] for i,(a,b,c,d) in enumerate(main+right+[gate])]
    size=[18.,11.2];label=family+' · '+wing
    m=dict(id=name,name=label,label=label,family=family,size=size,start=geom.HOME,boxes=boxes,
           challenge='沿封闭区外侧巡检三站，经西侧返回起点',duplicate='',hash=geom.wall_hash(size,boxes),
           occupied_m2=sum((c-a)*(d-b) for a,b,c,d,h in boxes))
    require(world.maps.separate(boxes),'intersect '+name)
    for i in range(32):
        v=(5*n+i)%16
        low=[[16.6,1.2],[15.2,1.2],[14.,1.2],[12.2,1.2]][v//4]
        top=[[16.6,10.],[15.2,10.],[13.4,10.],[12.6,10.]][v%4]
        m['points']=[[7.2+.2*((j+group)%4),4.4+.4*((n*3+group+i//16)%7)],*([top,low] if (j+group+i//16)%2 else [low,top])]
        if min(geom.route.clearance(m,p) for p in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if not legs or math.dist(m['start'],legs[0][0])<1.5:continue
        side=1 if legs[0][0][1]>5.6 else -1
        dx=.143+.0062*((n*17)%32)
        legs[0][:0]=[[1.8+.3*dx,5.6+side*.3],[1.8+dx,5.6+side]]
        legs[-1][-2]=[1.2,5.6]
        if not geom.planner.allowed(m,geom.area(True),legs):continue
        closure=dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
        late=11600+int(hashlib.sha256(('unseen/v1/'+name).encode()).hexdigest()[:8],16)%1350
        row=dict(site=name,label=label,family=family,east=wing,**identify(m),stations=i,
                 late=late,kind='avoid_right' if side>0 else 'avoid_left',steps=sum(map(len,legs))+3)
        return m,closure,row
    raise ValueError('no connected route '+name)

def validate(bank):
    require(sha(ATLAS)==ARCHIVE and bank['device'] is False,'history')
    with ATLAS.open(encoding='utf-8-sig') as fp:old=list(csv.DictReader(fp))
    rows=bank['table']
    ids=['Z'+str(401+i) for i in range(32)]
    require([r['site'] for r in rows]==ids and sorted(bank['maps'])==sorted(bank['closures'])==ids,'roster')
    for k,col in [('site','地图'),('grid_cm','厘米栅格SHA256'),('shape_sha256','归一形状SHA256')]:
        require(len({r[k] for r in rows}|{r[col] for r in old})==428,'duplicates '+k)
    require(len({(r['family'],r['east']) for r in rows})==32,'cross')
    for r in rows:
        s=r['site'];m=bank['maps'][s];c=bank['closures'][s]
        require(all(b[4]==(7+(i+int(s[1:])-401)%5)/5 for i,b in enumerate(m['boxes'])) and s==m['id'] and all(r[k]==x for k,x in identify(m).items()) and m['hash']==geom.wall_hash(m['size'],m['boxes']),'map drift')
        require(c['reservation']==geom.area(True) and geom.planner.allowed(m,c['reservation'],c['legs']) and
                c['legs'][-1][-2:]==[[1.2,5.6],geom.HOME] and sum(map(len,c['legs']))+3==r['steps'],'unreachable')
    return bank
def generate(n):
    with ProcessPoolExecutor(n) as pool:parts=list(pool.map(layout,range(32)))
    return validate(dict(device=False,source=sha(Path(__file__)),protocol=sha(HERE/'plan.md'),history=ARCHIVE,
        table=[r for m,c,r in parts],maps={m['id']:m for m,c,r in parts},closures={m['id']:c for m,c,r in parts}))
if __name__=='__main__':
    b=generate(int(sys.argv[1]));f=HERE/'地图冻结.json'
    if not f.exists():write(f,b)
    require(load(f)==b,'bank changed')
    print('MATCH layouts',len(b['maps']),sha(f))
