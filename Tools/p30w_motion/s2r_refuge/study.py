"""Fixed-clock generalization experiment. No device I/O. No future occupancy in the planner."""
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_vantage import study as previous
from s2r_sentinel import study as old
from s2r_sentinel.sight_maps import CAT
from s2r_recovery.layouts import footprint
from s2r_detour.score import sha,load,require,read
from . import planner

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_refuge/main'
LAYOUT=HERE.parent/'layout/正式'
OLD=old.OLD.parent/'提前观测01'
runs=previous.ex.runs
write=previous.write


def assemble(cfg,maps,lanes):
    prior={r['grid_cm'] for r in read(CAT)}
    fresh={footprint(s) for s in maps.values()}
    require(len(prior)==224 and len(fresh)==32 and not fresh&prior and set(maps)==set(lanes)==set(planner.SITES),'duplicate map')
    home=[1.2,4.]
    plans={}
    cond={}
    pending=[]
    refused=[]
    for site in planner.SITES:
        scene=maps[site]
        lane=lanes[site]
        require(scene['start']==home and scene['id']==site and lane['anchor']==[1.2,4.,0.] and
                lane['distance']==1.4 and lane['radius']==.14 and lane['speed']==1. and
                planner.route.itinerary(scene)==lane['legs'],'geometry')
        result=planner.select(scene,lane['zone'])
        require(result['legs']==lane['detour'] and result['status']==lane['status'],'planner mismatch '+site)
        plans[site]=dict(result,cells=[lane['zone']])
        for arm in ('direct','avoid'):
            for k in planner.PAIRS+(planner.EXTRA if arm=='avoid' else ()):
                name=arm+'_'+k
                item=[site,name,'lookout']
                if arm=='avoid' and not result['legs']:
                    refused.append(dict(site=site,kind=name,reason=result['reason']))
                    continue
                c=planner.world(site,k)
                if k in planner.EXTRA:
                    try:c=previous.field.flank(scene,result['legs'][0],c,c['side'])
                    except ValueError:
                        refused.append(dict(site=site,kind=name,reason='crossing_outside'))
                        continue
                cond.setdefault(name,{})[site]=c
                pending.append(item)
    return dict(cfg,home=home,maps=maps,closures=plans,conditions=cond,layout='refuge',jobs=pending,
           rejected=refused,scenario={},entries={},reference={},refuge={p.name:sha(p) for p in
           (Path(__file__),Path(planner.__file__),HERE/'plan.md',LAYOUT/'地图.json',LAYOUT/'通道.json',CAT)})


def design():
    require(sha(LAYOUT/"地图.json")=="977b8639293ce07e6d62000d4c8667e357c61ab1c843cb2c608dab203a85117a" and sha(LAYOUT/"通道.json")=="cd1bb02ad2e86e48809ede8db074576ab24603a08aaac069208e822b7119982c","unfrozen map")
    require(sha(OLD/'SHA256SUMS')=='1c8386d637dc733d5e3fbab30f7c1e3793ea6a581e2ba9f96165ebdbe59d6cd1','parent')
    cfg,model=old.design()
    require(cfg==load(OLD/'巡检/设计.json'),'sources')
    for k in ('schedule','sentinel'):cfg.pop(k)
    spec=assemble(cfg,load(LAYOUT/'地图.json'),load(LAYOUT/'通道.json'))
    return spec,model


def launch(dest,n,spec):
    cfg,model=design()
    print('planned',len(cfg['jobs']),'skipped',len(cfg['rejected']),flush=True)
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',previous.job):
        runs.launch(dest,n,[[*spec,'lookout']] if spec else None)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
