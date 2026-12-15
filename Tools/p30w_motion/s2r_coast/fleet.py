"""Offline SE2 diagnostics. Original maps only, no route approvals or device interface."""
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from s2r_sentinel.breadth import mission,route,dispatch,csv_out,save,DATA,sha,require,PINS,footprint
from s2r_sentinel import ledger

from s2r_refuge.fleet import FREEZE as ORIGINAL
from s2r_frontier.map_verify import normalized
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coast'
CAT=HERE/'main/地图/目录.csv'
FREEZE={**ORIGINAL,CAT:'dcb15afa29066165a85924dc5f34b2a5f6dbf3a7fd929ec571129e6dfebc9b6a',
        DATA/'视觉/起点与转向01/地图/地图.json':'3702c634e019fa2b23480deb245b3cd97aa1a32f32289a98c3d885b0bd48f837',
        DATA/'视觉/余转与预警01/地图/地图.json':'618c7271ce9db294eac7938bdba4b953595bfdf2cd0a4e9886e4f393c0d174d3'}

def design():
    require(all(sha(k)==v for k,v in FREEZE.items()),'inputs changed')
    with CAT.open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
    cache={}
    maps={}
    require(len(rows)==len(set(r['grid_cm'] for r in rows))==320 and len({r['family'] for r in rows})==107,'scope')
    for row in rows:
        path=DATA/row['source']
        require(path in FREEZE,'unfrozen')
        if path not in cache:
            data=json.loads(path.read_text())
            cache[path]=data.get('sites',data)
        site=row['site']
        scene={'id':site,**cache[path][site]}
        require(site.isalnum() and scene['id']==site and site not in maps and scene['family']==row['family']
                and footprint(scene)==row['grid_cm'],'map mismatch '+site)
        maps[site]=scene
    require(len({normalized(s) for s in maps.values()})==320,'equivalent geometry')
    return maps,rows

def pins():
    files=[Path(__file__),Path(mission.__file__),Path(route.__file__),Path(dispatch.__file__),Path(ledger.__file__),
        mission.BASE/'转向模型/model_v2.json',mission.BASE/'运动策略/policy.json',HERE/'fleet/plan.md',
        *[dispatch._AGENT/(name+'.py') for name in ('engine','router','interlocks','protocol')],*FREEZE]
    return {str(p):sha(p) for p in files}

def launch(root):
    maps,rows=design()
    checks=pins()
    root.mkdir()
    save(root/'设计.json',dict(maps=maps,inputs=checks,cases=ledger.CASES,device=False,model='SE2',authorized=False))
    csv_out(root/'选图.csv',rows)
    results={}
    with ProcessPoolExecutor(12) as pool:
        tasks={}
        for site,scene in maps.items():
            path=root/site
            path.mkdir()
            for case in ledger.CASES:
                tasks[pool.submit(mission.simulate,scene,case,path)]=(site,case)
        for future in as_completed(tasks):
            site,case=key=tasks[future]
            try:result=future.result()
            except Exception as exc:
                result=dict(id=site,case=case,passed=False,status='ERROR',reason=type(exc).__name__,error=str(exc))
            results[key]=result
            print('DONE',*key,result['reason'],result['passed'],flush=True)
    require(pins()==checks,'changed inputs')
    save(root/'回执.json',[results[k] for k in tasks.values()])

if __name__=='__main__':launch(Path(sys.argv[1]))
