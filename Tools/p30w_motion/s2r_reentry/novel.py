"""New geometry and clock schedules fixed before rollout. No input from simulation outcomes."""
import hashlib,sys,json,math
from copy import deepcopy
from pathlib import Path
from . import formal,run
from .run import sha,require,HERE
from s2r_clearview import matrix,phase
from s2r_crossing.grade import read
from s2r_coasting import world
from s2r_vantage.field import flank
from s2r_sweep import layout as geom

ATLAS=phase.HERE.parent/'atlas/正式/地图.csv'
def build_map(j):
    s='V'+str(901+j)
    n=(j*9+3)%32
    m=world.maps.shape(n)
    k=n%16
    boxes=m['boxes'][:len(geom.bank.DESIGNS[k][2])+1]
    a=12.6+.2*(j%3);b=3.4+.2*(j%4)
    boxes.extend([[a,b,a+.6,b+2.,1.4],[a+.6,b,a+1.6,b+.6,1.8],
                  [13.6,7.2,14.2,8.4+.2*(j%2),2.]])
    require(world.maps.separate(boxes),'collision')
    label=geom.bank.DESIGNS[k][1]+'折角柜'+str(j+1)
    size=[16.4,11.2]
    m.update(id=s,name=label,label=label,size=size,boxes=boxes,
       occupied_m2=sum((c-a)*(d-b) for a,b,c,d,_ in boxes),hash=geom.wall_hash(size,boxes))
    for i in range(16):
        p=(j*3+i)%16
        low=[[15.,1.2],[14.2,1.4],[13.4,1.],[12.4,1.2]][p//4]
        high=[[15.,10.],[14.2,10.],[13.,9.8],[12.6,10.]][p%4]
        m['points']=[[7.2+.2*(j%4),4.6+.4*(j%6)],*([high,low] if j%2 else [low,high])]
        if min(geom.route.clearance(m,q) for q in m['points'])<.95:continue
        legs=geom.route_for(m,True)
        if legs is None:continue
        first=legs[0][0]
        if math.dist(m['start'],first)<1.5:continue
        dx=.04+.01*j
        # New first two waypoint bearings, still on the checked side of the closure.
        sign=1 if first[1]>5.6 else -1
        legs[0][:0]=[[1.8+dx,5.6+sign*.5],[1.8+2*dx,5.6+sign]]
        if not geom.planner.allowed(m,geom.area(True),legs):continue
        return m,dict(legs=legs,status='SIMULATE',cells=[geom.area(False)],reservation=geom.area(True))
    raise ValueError('route '+s)

def design():
    prior=read(ATLAS)
    grids={r['grid_cm'] for r in prior};shapes={r['shape_sha256'] for r in prior}
    require(len(grids)==len(shapes)==len(prior)==352,'atlas')
    base=matrix.cases()[0]['standard']
    cases={};jobs=[];maps={};closures={};table=[]
    for j in range(8):
        m,closure=build_map(j)
        site=m['id'];maps[site]=m;closures[site]=closure
        digest=hashlib.sha256(json.dumps(geom.normalized(m),default=str,separators=(',',':')).encode()).hexdigest()
        grid=geom.footprint(m)
        require(digest not in shapes and grid not in grids,'repeated geometry')
        grids.add(grid);shapes.add(digest)
        key=hashlib.sha256(('forecast-turn/1/'+site).encode()).digest()
        early=9550+int.from_bytes(key[:2],'big')%1171
        late=11750+int.from_bytes(key[2:4],'big')%1271
        up=closure['legs'][0][0][1]>5.6
        table.append(dict(site=site,label=m['label'],family=m['family'],grid_cm=grid,shape_sha256=digest,
            heading=math.atan2(closure['legs'][0][0][1]-5.6,closure['legs'][0][0][0]-1.8),
            early=early,late=late,kind='avoid_right' if up else 'avoid_left',tasks=sum(map(len,closure['legs']))+3))
    for group,mode in [('early','forecast'),('early','reference'),('late','forecast'),('late','reference'),('clear','forecast')]:
        tag=group+'_'+mode;d=deepcopy(base);cfg=d['cfg']
        cfg.update(maps=maps,closures=closures,horizon=20000,jobs=[],conditions={})
        d.update(tasks=cfg['jobs'],horizon=20000)
        for row in table:
            s=row['site']
            k='avoid_clear' if group=='clear' else row['kind']
            c=deepcopy(base['cfg']['conditions'][k]['U801'])
            if c['target']:
                c=flank(maps[s],closures[s]['legs'][0],c,c['side'])
                c.update(start=row[group]-c['at'],reference=row[group])
            cfg['conditions'].setdefault(k,{})[s]=c
            require(run.geometry(d,s,k)[0]==bool(c['target']),'forward')
            cfg['jobs'].append([s,k,'lookout'])
            jobs.append([tag,s,k,mode,50,.55,False])
        cases[tag]=d
    return dict(stage='unseen',device=False,inputs=run.pins(),formal=formal.sources(),cases=cases,jobs=jobs,table=table,
              maps={p.name:sha(p) for p in [ATLAS,HERE/'新图计划.md',Path(__file__)]})

if __name__=='__main__':formal.invoke(Path(sys.argv[1]),int(sys.argv[2]),design())
