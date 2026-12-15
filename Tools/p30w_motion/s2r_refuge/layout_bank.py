"""Geometry-only holdouts. Never read rollout results or invoke a simulation."""
import csv
import json
import math
from pathlib import Path
import sys

from patrol30 import route
from s2r_frontier.map_verify import inspect_scene, normalized, segment_margin
from s2r_recovery.layouts import footprint
from s2r_rgb.maps import footprint as geometry_hash
from s2r_rgb.inputs import require, sha

ROOT=Path(__file__).resolve().parents[3]
CAT=ROOT/'unit_tests/task_p30w_s2r_reserve/main/环境目录.csv'
BASE=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
CAT_HASH='8989e7cce9f5f2fc8ebf6ca19dad5d2a30b47c6d90f8b18ad9e76a1c5d8e89cd'
SIZE=[9,8]
HOME=[1.2,4.]
ZONE=[2.2,1.8,3.,6.2,1.]
# Coded in 20 cm cells. No physical walking lane wall is inserted.
DESIGNS=(
    ('回收分拣','分拣长带',[(26,11,30,29),(30,16,34,20)]),
    ('回收分拣','称重台',[(25,24,34,29),(27,11,32,18)]),
    ('机电装配','双臂工作站',[(26,11,30,18),(30,16,34,28),(26,24,30,28)]),
    ('机电装配','检具柜',[(27,12,31,29),(25,25,27,29),(31,12,35,16)]),
    ('包装复核','回转平台',[(26,13,34,27),(28,10,31,13),(31,27,34,30)]),
    ('包装复核','封箱线',[(26,11,29,23),(30,20,34,29),(25,26,28,29)]),
    ('工具周转','空框货架',[(26,10,34,14),(26,14,29,26),(26,26,34,30)]),
    ('工具周转','工具岛',[(26,12,30,17),(28,18,33,22),(26,24,32,29)]),
    ('滤材制造','烘干柜',[(26,11,32,26),(32,21,35,26),(25,26,29,29)]),
    ('滤材制造','压合工位',[(23,10,33,14),(29,14,33,22),(26,23,34,28)]),
    ('冷链分配','装卸台',[(27,12,34,17),(26,19,29,29),(29,25,34,29)]),
    ('冷链分配','隔热板库',[(27,11,30,29),(32,14,35,26),(25,26,27,29)]),
    ('工件清洁','双排清洗槽',[(25,11,34,17),(25,23,34,29),(31,17,34,23)]),
    ('工件清洁','回流周转架',[(27,11,34,15),(29,15,32,29),(26,20,29,23)]),
    ('配电维护','分段控制柜',[(26,10,29,28),(31,12,34,19),(31,23,34,29)]),
    ('配电维护','冷却管廊',[(29,11,34,29),(26,11,29,14),(26,25,29,28)]),
)


def baseline():
    require(sha(CAT)==CAT_HASH,'catalog changed')
    grids=set()
    shapes=set()
    cache={}
    with CAT.open(encoding='utf-8-sig') as file:
        # Only map IDs, file locations and occupancy hashes are used.
        for row in csv.DictReader(file):
            path=BASE/row['source']
            if path not in cache:
                obj=json.loads(path.read_text())
                cache[path]=obj.get('sites',obj)
            scene=cache[path][row['site']]
            require(footprint(scene)==row['grid_cm'],'old geometry')
            grids.add(row['grid_cm'])
            shapes.add(normalized(scene))
    require(len(grids)==224,'baseline coverage')
    return grids,shapes


def geometry(n):
    j=n%16
    family,name,raw=DESIGNS[j]
    low=j%2==0
    closed=n>=16
    rects=list(raw)
    if low or closed:
        rects.append((10-j%3,0,16+j%2,8))
    if not low or closed:
        rects.append((8+j%3,32,16,40))
    # Divider on the blocked side. The opposite end stays open in the first cohort.
    if low != closed:
        rects.append((7+j%2,11,11,15))
    else:
        rects.append((7+j%2,25,11,29))
    boxes=[[a/5,b/5,c/5,d/5,(7+((i+j)%5))/5] for i,(a,b,c,d) in enumerate(rects)]
    label=name+('双端封闭' if closed else '北端开放' if low else '南端开放')
    return dict(id='R'+str(501+n),name=label,label=label,family=family,size=SIZE,start=HOME,boxes=boxes,
                challenge='穿过固定人行通道后点检三站并返航，另查禁入通道时的连通性',
                occupied_m2=sum((c-a)*(d-b) for a,b,c,d in rects)/25,
                hash=geometry_hash(SIZE,boxes),duplicate='')


def barrier(scene):
    left,bottom,right,top,_=ZONE
    require(all(a>=right or c<=left or b>=top or d<=bottom for a,b,c,d,_ in scene['boxes']),'lane overlap')
    require(route.clear(scene,[2.6,2],[2.6,6],.14),'pedestrian path')
    return dict(scene,boxes=scene['boxes']+[ZONE])


def path_rows(scene,legs,arm):
    p=scene['start']
    old=0.
    rows=[]
    for i,(leg,goal) in enumerate(zip(legs,[*scene['points'],scene['start']],strict=True)):
        for q in leg:
            yaw=math.atan2(q[1]-p[1],q[0]-p[0])
            turn=math.remainder(yaw-old,2*math.pi)
            length=math.dist(p,q)
            margin=segment_margin(scene,p,q)
            require(0<length<=2.600001 and margin>=.8-1e-9,'edge')
            rows.append(dict(site=scene['id'],route=arm,leg=i,step=len(rows),x0=p[0],y0=p[1],x1=q[0],y1=q[1],
                             length_m=length,clearance_m=margin,turn_deg=math.degrees(turn),
                             estimated_s=length/.20+abs(turn)/.18+2.))
            p,old=q,yaw
        require(math.dist(p,goal)<1e-8,'station mismatch')
    return rows


def candidates(n):
    for k in range(16):
        m=(n*5+k)%16
        upper=[(7.8,6.8),(7.4,7.),(6.6,7.),(6.2,6.8)]
        lower=[(7.8,1.2),(7.4,1.),(6.6,1.),(6.2,1.2)]
        pair=[list(upper[m//4]),list(lower[m%4])]
        if (n%2==0) != (n>=16):
            pair.reverse()
        yield [[4.2,4.],*pair]


def choose(base,n,rejected):
    site=base['id']
    for k,points in enumerate(candidates(n)):
        scene=dict(base,points=points)
        try:
            require(min(route.clearance(scene,p) for p in points)>=.95,'station clearance')
            legs=route.itinerary(scene)
            head,_=inspect_scene(site,scene)
            rows=path_rows(scene,legs,'original')
            overlay=barrier(scene)
            try:
                other=route.itinerary(overlay)
            except ValueError as exc:
                if str(exc)!='no route':
                    raise
                other=None
            if other is not None:
                require(sum(map(len,other))+3<=48,'diversion count')
                rows.extend(path_rows(overlay,other,'detour'))
            require(max(r['estimated_s'] for r in rows)<30,'time screen')
        except ValueError as exc:
            if str(exc) not in ('station clearance','length or count','no detour','time screen',
                                'diversion count','no route'):
                raise
            rejected.append(dict(site=site,attempt=k,stage='stations',points=points,reason=str(exc)))
            continue
        require(bool(other)==(n<16),'fixed topology '+site)
        if not other:
            rejected.append(dict(site=site,attempt=k,stage='detour',points=points,reason='no route'))
        lane=dict(anchor=[1.2,4.,0.],distance=1.4,line_offset=0.,entry_plus=[2.6,2.],entry_minus=[2.6,6.],
                  radius=.14,speed=1.,zone=ZONE,legs=legs,detour=other,
                  status='SIMULATE' if other else 'REVIEW',reason='connected' if other else 'no route')
        head.update(grid_cm=footprint(scene),candidate=k,status=lane['status'],
                    detour_tasks=sum(map(len,other))+3 if other else None,
                    detour_m=sum(r['length_m'] for r in rows if r['route']=='detour') if other else None,
                    peak_s=max(r['estimated_s'] for r in rows))
        return scene,lane,head,rows
    raise ValueError('no candidate '+site+' '+str(rejected[-3:]))


def build():
    grids,shapes=baseline()
    maps,lanes={},{}
    inventory,steps,rejected=[],[],[]
    for n in range(32):
        base=geometry(n)
        key,shape=footprint(base),normalized(base)
        require(key not in grids and shape not in shapes,'duplicate '+base['id'])
        grids.add(key)
        shapes.add(shape)
        scene,lane,head,rows=choose(base,n,rejected)
        maps[base['id']]=scene
        lanes[base['id']]=lane
        inventory.append(head)
        steps.extend(rows)
    return maps,lanes,inventory,steps,rejected


def export(dest):
    maps,lanes,rows,steps,refused=build()
    dest.mkdir(exist_ok=True)
    for name,values in [('地图',maps),('通道',lanes)]:
        with (dest/(name+'.json')).open('x') as f:
            json.dump(values,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
    for name,values in [('布局',rows),('分段',steps),('拒绝',refused)]:
        with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)
    print('layouts',len(maps),'routes',len(rows)+sum(bool(r['detour']) for r in lanes.values()),
          'edges',len(steps),'rejections',len(refused))


if __name__=='__main__':
    export(Path(sys.argv[1]))
