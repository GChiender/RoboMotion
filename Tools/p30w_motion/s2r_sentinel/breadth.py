"""Broad, static planning and link failure regression. Never dispatch to a device."""
import sys,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from patrol30 import mission,route,dispatch
from .sight_maps import CAT,PINS,DATA,sha,require,footprint
from .study import HERE
from s2r_mission.branch import csv_out


def pick(rows):
    chosen={}
    for r in rows:chosen.setdefault(r['family'],r)
    return list(chosen.values())


def design():
    require(all(sha(p)==v for p,v in PINS.items()),'modified input')
    cache={}
    with CAT.open(encoding='utf-8-sig') as f:
        chosen=pick(csv.DictReader(f))
    require(len(set(r['site'] for r in chosen))==len(chosen)==len(set(r['grid_cm'] for r in chosen))==99,'scope')
    maps={}
    for r in chosen:
        p=DATA/r['source']
        require(p in PINS,'map')
        if p not in cache:
            data=json.loads(p.read_text())
            cache[p]=data.get('sites',data)
        site=r['site']
        scene={'id':site,**cache[p][site]}
        require(scene['id']==site and scene['family']==r['family'] and footprint(scene)==r['grid_cm'],'identity')
        maps[site]=scene
    return maps,chosen


def save(path,value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def launch(root,n):
    require(1<=n<=20,'workers')
    maps,rows=design()
    sources=[Path(__file__),Path(mission.__file__),Path(route.__file__),Path(dispatch.__file__),
        mission.BASE/'转向模型/model_v2.json',mission.BASE/'运动策略/policy.json',HERE.parent/'sweep/plan.md',
        *[dispatch._AGENT/(name+'.py') for name in ('engine','router','interlocks','protocol')],*PINS]
    checks={str(p):sha(p) for p in sources}
    root.mkdir()
    save(root/'设计.json',dict(maps=maps,inputs=checks,cases=['nominal','link'],device=False,model='SE2'))
    csv_out(root/'选图.csv',rows)
    data={}
    with ProcessPoolExecutor(n) as pool:
        tasks={}
        for site,scene in maps.items():
            path=root/site
            path.mkdir()
            for kind in ('nominal','link'):
                tasks[pool.submit(mission.simulate,scene,kind,path)]=(site,kind)
        for future in as_completed(tasks):
            key=tasks[future]
            v=data[key]=future.result()
            print('DONE',*key,v['reason'],v['passed'],flush=True)
        require(checks=={str(p):sha(p) for p in sources},'inputs changed')
        save(root/'回执.json',[data[k] for k in tasks.values()])


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
