"""Separate, targeted geometries with the aisle that was absent from the initial plans."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys,math,hashlib
from .rooms import HERE,BANK,validate,geom,world,identify,load,write,sha,require,origin,predict,versions
FULL=HERE/'全部地图.json'
def layout(i):
    s='J'+str(533+i)
    base=origin.rooms()
    m=deepcopy(base['maps']['Z426']);c=deepcopy(base['closures']['Z426'])
    x=.2*(i%4);dy=.2*(i//4)
    def plus(a,b):return round(a+b,3)
    boxes=m['boxes']
    for b in boxes[3:6]:
        for j in (0,2):b[j]=plus(b[j],x)
    for j in (4,5):
        for k in ((1,) if j==5 else (1,3)):boxes[j][k]=plus(boxes[j][k],dy)
    boxes[3][2]=plus(boxes[3][2],.2*(i%3))
    boxes[5][2]=plus(boxes[5][2],-.2*(1+i//4))
    boxes[1][4]=1.8
    boxes.append([7.6+.2*(i%3),8.6,8.6+.2*(i%3),9.2+.2*(i//3),1.8])
    label='阶梯料台 · 紧凑交错柜 '+str(i+1)
    m.update(id=s,name=label,label=label,hash=geom.wall_hash(m['size'],boxes),
        occupied_m2=sum((c-a)*(d-b) for a,b,c,d,h in boxes))
    require(world.maps.separate(boxes),'collision '+s)
    # Keep station positions. The central portion of this reference route follows the aisle offset.
    leg=c['legs'][2]
    for j in range(2,9):
        leg[j][0]=plus(leg[j][0],x)
        if 3<=j<=6:leg[j][1]=plus(leg[j][1],dy)
    require(geom.planner.allowed(m,c['reservation'],c['legs']),'route '+s)
    r=deepcopy(base['table'][25])
    r.update(site=s,label=label,east='定向交错',**identify(m),late=11600+int(hashlib.sha256(s.encode()).hexdigest()[:6],16)%1350)
    return m,c,r,predict.suggest(m,c)
def build():
    b=validate(load(BANK))
    require(b['versions']==versions() and sha(BANK)=='ffe1785a4b91936f39304bc51839579be7caf3faac49b8b7a6d466288e8b491a','frozen first test')
    with ProcessPoolExecutor(8) as pool:parts=list(pool.map(layout,range(8)))
    for m,c,r,p in parts:
        s=m['id']
        b['maps'][s]=m;b['closures'][s]=c;b['proposals'][s]=p;b['table'].append(r)
    from .rooms import previous,csv
    with previous.ATLAS.open(encoding='utf-8-sig') as fp:old=list(csv.DictReader(fp))
    for k,col in [('site','地图'),('grid_cm','厘米栅格SHA256'),('shape_sha256','归一形状SHA256')]:
        require(len({r[k] for r in origin.rooms()['table']+b['table']}|{r[col] for r in old})==468,k)
    b.update(challenge=sha(Path(__file__)),extra=sha(HERE/'加测计划.md'))
    return b
if __name__=='__main__':
    data=build()
    if not FULL.exists():write(FULL,data)
    require(data==load(FULL),'freeze')
    print('MATCH 40',sha(FULL))
    for s,r in list(data['proposals'].items())[32:]:print(s,r['action'],r['why'])
