"""Prospective geometry changes; no trajectories available to the generator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import dist
import sys
from s2r_sweep import layout as old
from s2r_sweep import atlas
from .proof import OLD,HERE,sha,read,require,load,save
from .study import write
bank=old.bank
SITES=['T'+str(701+i) for i in range(32)]

def separate(boxes):
    return all(max(a,l)>=min(c,r) or max(b,u)>=min(d,v)
        for i,(a,b,c,d,_) in enumerate(boxes) for l,u,r,v,_ in boxes[i+1:])

def shape(n):
    j=n%16
    high=(j+n//16)%2==0
    family,title,units=bank.DESIGNS[j]
    screen=[(a+22,b+7+(j%3),c+22,d+7+(j%3)) for a,b,c,d in units]
    # Coordinates are integer 20 cm cells.
    L=15+j%4;R=30+j%3;H=13+j%4
    screen.append((L,56-H,R,56) if high else (L,0,R,H))
    if n<16:
        screen.append((62,20+j%4,65,31+j%4))
        label=title+'东侧隔离墩'
    else:
        screen+=[(35+j%3,48,43+j%3,51),(49,47,55,50)] if high else [(35+j%3,5,43+j%3,8),(49,6,55,9)]
        label=title+'分段货架'
    label+=('南绕' if high else '北绕')
    boxes=[[a/5,b/5,c/5,d/5,(7+(i+j)%5)/5] for i,(a,b,c,d) in enumerate(screen)]
    require(separate(boxes),'overlap '+str(n))
    size=[15.2,11.2]
    return dict(id=SITES[n],name=label,label=label,family=family,size=size,start=old.HOME,boxes=boxes,
        challenge='绕过通道，完成三站，经过西侧暂存点回正',occupied_m2=sum((c-a)*(d-b) for a,b,c,d in screen)/25,
        hash=old.wall_hash(size,boxes),duplicate='')

def scene(n):
    m=shape(n)
    require(old.route.clear(m,[old.X,3.6],[old.X,7.6],.14),'corridor')
    for i in range(16):
        j=(n*11+i)%16
        a=[[13.8,10.],[12.4,10.],[13.,9.4],[11.8,10.2]][j//4]
        b=[[13.6,1.2],[12.2,1.],[13.,1.8],[11.8,1.2]][j%4]
        s=dict(m,points=[[7.6+(n%3)*.2,5.+.4*(n%4)],*([a,b] if n%2 else [b,a])])
        if min(old.route.clearance(s,p) for p in s['points'])<.95:continue
        legs=old.route_for(s,True)
        if not legs:continue
        parts=bank.path_rows(old.planner.marked(s,old.area(True)),legs,'buffer')
        return s,legs,parts,i
    raise ValueError('no route '+SITES[n])

def generate(out):
    originals=atlas.collect()
    grids={r['grid_cm'] for r in originals}
    shapes={old.normalized(r) for r in originals}
    require(len(grids)==288,'old count')
    index=[];maps={};plans={};pieces=[]
    with ProcessPoolExecutor(6) as pool:
        for s,(m,legs,parts,i) in zip(SITES,pool.map(scene,range(32)),strict=True):
            key=old.footprint(m);desc=old.normalized(m)
            require(m['id']==s and key not in grids and desc not in shapes,'duplicate '+s)
            grids.add(key);shapes.add(desc)
            maps[s]=m;plans[s]=legs;pieces.extend(parts)
            index.append(dict(site=s,label=m['label'],family=m['family'],grid_cm=key,wall=m['hash'],
                cohort='divider' if int(s[1:])<717 else 'racks',choice=i,buffer_tasks=len(parts)+3,
                buffer_m=sum(x['length_m'] for x in parts),min_clearance=min(x['clearance_m'] for x in parts)))
            print(s,i,len(parts),flush=True)
    out.mkdir()
    save(out,'布局',index);save(out,'分段',pieces)
    write(out/'地图.json',maps);write(out/'路线.json',plans)
    source='视觉/余转与预警01/地图/地图.json'
    save(out,'目录',read(OLD/'地图/目录.csv')+[dict(site=r['site'],label=r['label'],family=r['family'],
            grid_cm=r['grid_cm'],source=source) for r in index])

if __name__=='__main__':generate(Path(sys.argv[1]))
