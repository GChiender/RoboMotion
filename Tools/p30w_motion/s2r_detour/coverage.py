"""Topology only. Count the cost of a restricted crossing on all existing nominal maps."""
from pathlib import Path
import math,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from s2r_reserve import layouts
from s2r_mission.branch import read,csv_out
from s2r_rgb.inputs import require,write,sha
from patrol30 import route
from . import planning


def length(scene,legs):
    points=[scene['start']]+[p for leg in legs for p in leg]
    return sum(math.dist(a,b) for a,b in zip(points,points[1:]))


def one(args):
    site,scene,key,width=args
    ref=route.itinerary(scene)
    m=length(scene,ref)
    legs=None
    try:
        legs=planning.diverted(scene,width)
        status='planned'
    except ValueError as err:
        status=str(err)
        require(status in ('no route','endpoint outside valid grid','task budget'),'unknown '+status)
    n=length(scene,legs) if legs else None
    cells=planning.exclusion(scene,width)
    row=dict(site=site,grid_cm=key,width_cm=width*16+8,original_m=m,proposed_m=n,
             extra_m=n-m if legs else None,original_steps=3+sum(map(len,ref)),
             new_steps=3+sum(map(len,legs)) if legs else None,status=status,route_exists=int(legs is not None),
             original_x=scene['start'][0],original_y=scene['start'][1],simulated=0)
    return row,dict(site=site,width=width,home=scene['start'],cells=cells,legs=legs,status=status)


def coverage(out,n):
    out.mkdir()
    catalog=read(layouts.TEST/'环境目录.csv')
    jobs=[]
    sources={}
    for r in catalog:
        s=r['site']
        p=layouts.O/r['source']
        if p not in sources:
            import json
            data=json.loads(p.read_text())
            sources[p]=data.get('sites',data)
        scene=sources[p][s]
        require(layouts.footprint(scene)==r['grid_cm'],'grid '+s)
        for w in (10,12):jobs.append((s,scene,r['grid_cm'],w))
    require(len(jobs)==448 and len({x[2] for x in jobs})==224,'catalog')
    with ProcessPoolExecutor(n) as pool:rows,plans=zip(*pool.map(one,jobs))
    csv_out(out/'连通性.csv',rows)
    write(out/'规划.json',dict(maps={str(p.relative_to(layouts.O)):sha(p) for p in sources},plans=plans))
    print(Counter((r['width_cm'],r['status']) for r in rows))
if __name__=='__main__':coverage(Path(sys.argv[1]),int(sys.argv[2]))
