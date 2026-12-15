"""Geometry-only holdout. No trajectories are read while laying out the scenes."""
from concurrent.futures import ProcessPoolExecutor
import sys
from .trial import HERE,OLD,read,load,write,sha,require,save,Path
from s2r_coast import maps
from s2r_sweep import layout as geom
from s2r_vantage.field import flank
SITES=['U'+str(801+n) for n in range(32)]
FULL=SITES[::8]
REGION='视觉/停车响应01/地图/地图.json'

def scene(n):
    m=maps.shape(n)
    width=16.4
    j=n%16
    boxes=m['boxes']
    base=boxes[:len(geom.bank.DESIGNS[j][2])+1]
    # Aisles to either side of a pair of offset pillars or guard cabinets.
    t=13.2+.2*(j%4)
    u=3.6+.2*(j%3)
    a,b=1.4+.2*(n//16),1.4+.2*((j+1)%3)
    base+=[[t,u,t+.6,u+a,b],[t+.6 if n<16 else t-1.0,6.6,t+1.2 if n<16 else t-.4,8+.2*(j%3),a]]
    require(maps.separate(base),'overlap')
    label=geom.bank.DESIGNS[j][1]+('东廊双柱' if n<16 else '东廊错柜')+('北绕' if '北绕' in m['label'] else '南绕')
    size=[width,11.2]
    m.update(size=size,id=SITES[n],label=label,name=label,boxes=base,occupied_m2=sum((x-a)*(y-b) for a,b,x,y,_ in base),
          hash=geom.wall_hash(size,base))
    require(geom.route.clear(m,[4.6,3.6],[4.6,7.6],.14),'crossing')
    for i in range(16):
        p=(n*7+i)%16
        top=[[15.,10.],[14.4,10.],[13.,9.8],[12.6,10.2]][p%4]
        low=[[15.2,1.4],[14.2,1.],[13.4,1.4],[12.2,1.2]][p//4]
        s=dict(m,points=[[7.4+.2*(n%4),4.8+.4*(n%5)],*([top,low] if n%2 else [low,top])])
        if min(geom.route.clearance(s,q) for q in s['points'])<.95:continue
        legs=geom.route_for(s,True)
        if not legs:continue
        parts=geom.bank.path_rows(geom.planner.marked(s,geom.area(True)),legs,'buffer')
        if SITES[n] in FULL:flank(s,legs[0],{},1)
        return s,legs,parts,i
    raise ValueError('no route '+str(n))

def build(out):
    base=maps.atlas.collect()+list(load(OLD/'地图/地图.json').values())
    grids={geom.footprint(m) for m in base}
    shapes={geom.normalized(m) for m in base}
    require(len(grids)==len(shapes)==320,'old inventory')
    items=read(OLD/'地图/目录.csv')
    scenes={};routes={};rows=[];segments=[]
    with ProcessPoolExecutor(4) as pool:
        for site,(m,legs,parts,i) in zip(SITES,pool.map(scene,range(32)),strict=True):
            g=geom.footprint(m);h=geom.normalized(m)
            require(g not in grids and h not in shapes and site==m['id'],'duplicates')
            grids.add(g);shapes.add(h)
            scenes[site]=m;routes[site]=legs;segments.extend(parts)
            meta=dict(site=site,label=m['label'],family=m['family'],grid_cm=g)
            items.append(dict(meta,source=REGION))
            rows.append(dict(meta,wall=m['hash'],choice=i,buffer_m=sum(p['length_m'] for p in parts),
                min_clearance=min(p['clearance_m'] for p in parts),buffer_tasks=len(parts)+3,full=int(site in FULL)))
            print(site,i,len(parts),flush=True)
    out.mkdir()
    write(out/'地图.json',scenes);write(out/'路线.json',routes)
    for name,data in [('布局',rows),('分段',segments),('目录',items)]:save(out,name,data)
if __name__=='__main__':build(Path(sys.argv[1]))
