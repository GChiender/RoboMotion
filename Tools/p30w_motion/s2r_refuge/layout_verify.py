"""Independent checks of frozen layouts, including a continuous cut for closed gates."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys

from patrol30 import mission
from s2r_frontier.map_verify import normalized,segment_margin
from s2r_recovery.layouts import footprint
from s2r_rgb.inputs import require,sha
from .layout_bank import baseline,CAT_HASH


def crossing(legs,home):
    p=home
    hits=[]
    for leg in legs:
        for q in leg:
            if min(p[0],q[0])<=2.6<max(p[0],q[0]):
                hits.append(p[1]+(2.6-p[0])*(q[1]-p[1])/(q[0]-p[0]))
            p=q
    return hits


def inspect(scene,lane):
    home=scene['start']
    require(home==[1.2,4.] and scene['size']==[9,8] and scene['points'][0]==[4.2,4.],'geometry')
    require(lane['anchor']==[1.2,4.,0] and lane['distance']==1.4 and lane['line_offset']==0
            and lane['zone']==[2.2,1.8,3.,6.2,1.] and lane['radius']==.14 and lane['speed']==1.,
            'lane contract')
    a,b=lane['entry_plus'],lane['entry_minus']
    require(a==[2.6,2.] and b==[2.6,6.] and segment_margin(scene,a,b)>=.14
            and segment_margin(scene,b,a)>=.14,'lane disc')
    require(all(l>=3.0 or r<=2.2 or t<=1.8 or u>=6.2 for l,u,r,t,h in scene['boxes']),'lane interior')
    require(all(h>0 and 0<=l<r<=9 and 0<=u<t<=8 for l,u,r,t,h in scene['boxes']),'bounds')
    # Along x=2.6 expand only those walls intersecting the cut. Their covered
    # subset is sufficient to prove blockage, even without considering other walls.
    lower=any(l<=2.6<=r and u==0 and t+.8>1.8-.8 for l,u,r,t,h in scene['boxes'])
    upper=any(l<=2.6<=r and t==8 and u-.8<6.2+.8 for l,u,r,t,h in scene['boxes'])
    require(lower or upper,'unclassified ends')
    passage='closed' if lower and upper else 'north' if lower else 'south'
    counts,tasks=mission.plan(scene)
    require(len(tasks)<=48 and counts==list(map(len,lane['legs'])),'original plan')
    require([p for i,p,h,scan in tasks if not scan]==[p for leg in lane['legs'] for p in leg],'waypoints')
    require(len(crossing(lane['legs'],home))>=2 and crossing(lane['legs'],home)[0]==4.,'nominal crossing')
    require(segment_margin(scene,scene['points'][0],scene['points'][0])>=.95,'turning room')
    detour=lane['detour']
    if passage=='closed':
        require(detour is None and lane['status']=='REVIEW' and lane['reason']=='no route','invalid release')
    else:
        require(detour and lane['status']=='SIMULATE' and lane['reason']=='connected','false refusal')
        mask=dict(scene,boxes=scene['boxes']+[lane['zone']])
        counts,tasks=mission.plan(mask)
        require(len(tasks)<=48 and counts==list(map(len,detour)),'detour plan')
        require([p for i,p,h,scan in tasks if not scan]==[p for leg in detour for p in leg],'shortcut')
        hits=crossing(detour,home)
        require(len(hits)>=2 and (min(hits)>=7.-1e-9 if lower else max(hits)<=1.+1e-9),'wrong passage')
        p=home
        for leg,goal in zip(detour,[*scene['points'],home],strict=True):
            for q in leg:
                require(segment_margin(mask,p,q)>=.8-1e-9,'encroachment')
                p=q
            require(math.dist(p,goal)<1e-8,'detour destination')
    # This is only a wall ray from the assumed virtual camera. No field of view or detection inference.
    screen=['plus' if i==0 else 'minus' for i,q in enumerate((a,b)) if segment_margin(scene,[1.5,4.],q)<1e-9]
    require(len(screen)==1,'occluding divider')
    return dict(site=scene['id'],grid_cm=footprint(scene),passage=passage,blocked_ray=screen[0],
                first_station_clear_m=segment_margin(scene,scene['points'][0],scene['points'][0]),
                pedestrian_clear_m=segment_margin(scene,a,b),detour_cut_y=crossing(detour,home) if detour else None)


def verify(dest):
    maps=json.loads((dest/'地图.json').read_text())
    lanes=json.loads((dest/'通道.json').read_text())
    require(set(maps)==set(lanes)=={'R'+str(i) for i in range(501,533)},'IDs')
    old,shapes=baseline()
    require(len(shapes)==224,'old normalized geometry')
    checks=[]
    for k,scene in maps.items():
        row=inspect(scene,lanes[k])
        old.add(row['grid_cm'])
        shapes.add(normalized(scene))
        checks.append(row)
    require(len(shapes)==len(old)==256,'duplicates')
    report=dict(catalog_sha256=CAT_HASH,unique_cm=256,unique_normalized=256,
                passages=Counter(r['passage'] for r in checks),blocked_rays=Counter(r['blocked_ray'] for r in checks),
                digests={k:sha(dest/k) for k in ['地图.json','通道.json','布局.csv','分段.csv','拒绝.csv']})
    with (dest/'通道复核.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=checks[0])
        w.writeheader()
        w.writerows(checks)
    with (dest/'复核.json').open('x') as fp:
        json.dump(report,fp,ensure_ascii=False,indent=2)
        fp.write('\n')
    print(report)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
