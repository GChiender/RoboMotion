"""Build routes from collision geometry only. Never inspect motion or trial results."""
import sys,math,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from s2r_reentry.novel import geom,world,flank,ATLAS
from s2r_crossing.grade import read
from .experiment import PARENT,run,sha,require
from .context import HERE,load,write

def layout(n):
    name='W'+str(101+n);j=n%16
    old=world.maps.shape(n)
    boxes=old['boxes'][:len(geom.bank.DESIGNS[j][2])+1]
    x=12.8+.2*(j%4);y=2.8+.2*(j%5)
    if n<16:
        boxes+= [[x,y,x+.6,y+2.,1.6],[14.6,6.4,15.4,8.2+.2*(j%3),1.8],[12.,6.6,12.6,7.4,1.4]]
        variant='东侧三岛'
    else:
        boxes+=[[x,6.6,x+.8,8.4,1.8],[14.2,y,15.6,y+.6,1.5],[15.0,y+.6,15.6,y+1.8,1.8]]
        variant='侧柜检修位'
    require(world.maps.separate(boxes),'collision '+name)
    label=geom.bank.DESIGNS[j][1]+variant
    size=[17.2,11.2]
    m=dict(old,id=name,name=label,label=label,size=size,boxes=boxes,
         occupied_m2=sum((c-a)*(d-b) for a,b,c,d,_ in boxes),hash=geom.wall_hash(size,boxes))
    for i in range(16):
        p=(7*n+i)%16
        low=[[15.8,1.2],[14.4,1.2],[13.,1.2],[12.2,1.2]][p//4]
        high=[[15.8,10.],[14.4,10.],[13.,10.],[12.2,10.]][p%4]
        m['points']=[[7.2+.2*(n%4),4.8+.4*(n%5)],*([high,low] if (j+n//16)%2 else [low,high])]
        if min(geom.route.clearance(m,q) for q in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if legs is None or math.dist(m['start'],legs[0][0])<1.5:continue
        side=1 if legs[0][0][1]>5.6 else -1
        delta=.15+.018*(n%10)
        legs[0][:0]=[[1.8+.3*delta,5.6+side*.3],[1.8+delta,5.6+side]]
        if not geom.planner.allowed(m,geom.area(True),legs):continue
        c=dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
        digest=hashlib.sha256(json.dumps(geom.normalized(m),default=str,separators=(',',':')).encode()).hexdigest()
        seed=hashlib.sha256(('jointpatrol/v1/'+name).encode()).digest()
        row=dict(site=name,label=label,family=m['family'],shape_sha256=digest,grid_cm=geom.footprint(m),
            late=11600+int.from_bytes(seed[:2],'big')%1350,kind='avoid_right' if side>0 else 'avoid_left',
            stations=i,steps=sum(map(len,legs))+3)
        return m,c,row
    raise ValueError('layout '+name)

def build(n):
    with ProcessPoolExecutor(n) as pool:
        configs=list(pool.map(layout,range(32)))
    old=read(ATLAS)+read(run.HERE/'核验/布局.csv')+read(PARENT/'核验/布局.csv')
    rows=[r for m,c,r in configs]
    for k in ['grid_cm','shape_sha256','site']:require(len({v[k] for v in old+rows})==396,'duplicates '+k)
    return dict(maps={m['id']:m for m,c,r in configs},closures={m['id']:c for m,c,r in configs},table=rows,
        geom=sha(Path(__file__)),plan=sha(HERE/'地图计划.md'),device=False)

if __name__=='__main__':
    path=Path(sys.argv[1])
    result=build(int(sys.argv[2]))
    if path.exists():require(result==load(path),'layout mismatch')
    else:write(path,result)
    print('MATCH',len(result['maps']))
