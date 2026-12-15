"""Independent procedural stress suite for the pinned geometry-only preflight."""
import math,sys,hashlib,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_unseen import rooms as previous,run as origin
from s2r_unseen.rooms import geom,world,identify,load,write,sha,require
from . import predict
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_foresight/main'
BANK=HERE/'压力地图.json'
EAST=[
 ('长短柜交错',[(63,14,73,17),(66,26,77,30),(63,38,74,42)]),
 ('上移交错柜',[(62,13,74,17),(66,27,77,31),(63,39,75,43)]),
 ('下移分段柜',[(62,14,74,18),(66,25,78,29),(63,37,69,40),(69,37,75,41)]),
 ('双层错位岛',[(62,14,66,21),(69,24,76,27),(64,33,69,39),(73,35,75,41)])]

def layout(n):
    require(type(n)==int and 0<=n<32,'map id')
    group,j=divmod(n,8)
    family,main=previous.CENTER[j];wing,right=EAST[group]
    name='J'+str(501+n)
    high=(n+group+j//2)%2==0
    L=15+(2*j+group)%3;R=29+(j+group+2)%4;H=13+(j*3+group+1)%4
    gate=(L,56-H,R,56) if high else (L,0,R,H)
    boxes=[[a/5,b/5,c/5,d/5,(8+(i+n)%4)/5] for i,(a,b,c,d) in enumerate(main+right+[gate])]
    size=[18.,11.2];label=family+' · '+wing
    m=dict(id=name,name=label,label=label,family=family,size=size,start=geom.HOME,boxes=boxes,
           challenge='第二站至第三站经过东侧柜组，返回西侧',duplicate='',hash=geom.wall_hash(size,boxes),
           occupied_m2=sum((c-a)*(d-b) for a,b,c,d,h in boxes))
    require(world.maps.separate(boxes),'intersect '+name)
    for i in range(24):
        low=[[12.2,1.2],[12.4,1.2],[13.4,1.2]][i%3]
        top=[[15.2,10.],[15.6,10.],[14.8,10.],[16.2,10.]][(i//3+j//3)%4]
        m['points']=[[7.2+.2*((j+group)%4),4.4+.4*((n*3+group+i//12)%7)],low,top]
        if min(geom.route.clearance(m,p) for p in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if not legs or math.dist(m['start'],legs[0][0])<1.5:continue
        side=1 if legs[0][0][1]>5.6 else -1
        dx=.148+.0061*((n*13+7)%32)
        legs[0][:0]=[[1.8+.3*dx,5.6+side*.3],[1.8+dx,5.6+side]]
        legs[-1][-2]=[1.2,5.6]
        if not geom.planner.allowed(m,geom.area(True),legs):continue
        closure=dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
        late=11600+int(hashlib.sha256(('foresight/v1/'+name).encode()).hexdigest()[:8],16)%1350
        row=dict(site=name,label=label,family=family,east=wing,**identify(m),stations=i,
                 late=late,kind='avoid_right' if side>0 else 'avoid_left',steps=sum(map(len,legs))+3)
        return m,closure,row,predict.suggest(m,closure)
    raise ValueError('no connected path '+name)
def validate(bank):
    require(sha(previous.ATLAS)==previous.ARCHIVE and bank['device'] is False,'history')
    with previous.ATLAS.open(encoding='utf-8-sig') as fp:old=list(csv.DictReader(fp))
    rows=bank['table']
    ids=['J'+str(501+i) for i in range(32)]
    require([r['site'] for r in rows]==ids and sorted(bank['maps'])==sorted(bank['closures'])==sorted(bank['proposals'])==ids,'roster')
    first=origin.rooms()['table']
    for k,col in [('site','地图'),('grid_cm','厘米栅格SHA256'),('shape_sha256','归一形状SHA256')]:
        require(len({r[k] for r in first+rows}|{r[col] for r in old})==460,'duplicates '+k)
    require(len({(r['family'],r['east']) for r in rows})==32,'cross')
    for r in rows:
        s=r['site'];m=bank['maps'][s];c=bank['closures'][s]
        require(s==m['id'] and all(r[k]==x for k,x in identify(m).items()) and m['hash']==geom.wall_hash(m['size'],m['boxes']),'map drift')
        require(c['reservation']==geom.area(True) and geom.planner.allowed(m,c['reservation'],c['legs']) and
                c['legs'][-1][-2:]==[[1.2,5.6],geom.HOME] and sum(map(len,c['legs']))+3==r['steps'],'unreachable')
    return bank

def versions():
    return {p.name:sha(p) for p in (Path(__file__),Path(predict.__file__),HERE/'plan.md',origin.HERE.parent/'SHA256SUMS')}
def make(n):
    from s2r_lighting.scene import compile_rays
    compile_rays()
    with ProcessPoolExecutor(n) as pool:parts=list(pool.map(layout,range(32)))
    return validate(dict(device=False,versions=versions(),table=[r for m,c,r,a in parts],
        maps={m['id']:m for m,c,r,a in parts},closures={m['id']:c for m,c,r,a in parts},
        proposals={m['id']:a for m,c,r,a in parts}))

if __name__=='__main__':
    data=make(int(sys.argv[1]))
    if not BANK.exists():write(BANK,data)
    require(load(BANK)==data,'bank drift')
    print('MATCH 32',sha(BANK))
    for s,v in data['proposals'].items():
        if v['action']!='ORIGINAL':print(s,v['action'],v['why'],len(v['hazards']))
