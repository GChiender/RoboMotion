"""Run the preceding 0.24 friction matrix with one additional simulated veto."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_precision import matrix as m,verify
from s2r_drift import run as world
from s2r_dispatch.collate import read,csv_out
from . import fixture,guard,stereo,reference

PLAN=m.g.ROOT/'unit_tests/task_p30w_s2r_provenance/main/plan.md'
PRIOR='118d97213190b30b8007eca49f735c7ca296289b53de3255730719fff42b3be4'
SITES=('P04','P42')
DYNAMICS=('sr9','fit1')
CLEAN=('P04','P42','P19','P31','P24','P33','P47','P46','P69','P82','P11','P84','P93','P98')

def files():
    names=[Path(__file__),PLAN]+[Path(m_.__file__) for m_ in (fixture,guard,stereo,reference,verify)]
    return {str(f.relative_to(m.g.ROOT)):m.sha(f) for f in names}

def grid(kind):
    if kind=='clean':return [(s,'sr9','clean') for s in CLEAN]
    if kind=='fault':return [(s,d,v) for v in fixture.TRIALS for s in SITES for d in DYNAMICS]
    raise ValueError('invalid experiment')

def run(job):
    out,maps,cam,s,d,v=job
    mode='normal' if v=='clean' else 'common'
    seed=2000+int(s[1:])
    sim=m.sim
    cap=fixture.Capture(np.array(maps[s]['size'])/2,v,seed)
    class Extra(sim.Sensors):
        def update(self,t,w,monitor,goal,trigger):
            start=mode=='common' and monitor.blocked and t-monitor.block_at==2000
            reason=cap.tick(t,sim.packet(w)[:2],w.data.qpos[:7],start)
            if reason:monitor.trip('witness_'+reason)
            return super().update(t,w,monitor,goal,trigger)
    with patch.object(sim,'Sensors',Extra),patch.dict(world.MATERIAL,{'common':(.24,1000)}),m.scenario('lens' if v=='clean' else 'late'):
        entry=m.routes.old.run((out/v/'45',cam,s,'DW',d,mode))
    row=entry['row']
    p=out/v/'45'/mode/row['folder']
    save=p/'witness.npz'
    cap.save(save)
    m.require(cap.trigger==row['onset'],'trigger mismatch')
    data=dict(site=s,model=d,method=v,entry=entry,proof=m.sha(save),alarm=cap.alarm,reason=cap.gate.fault,
              observations=cap.gate.seen,seed=seed)
    m.write(out/v/f'{s}_{d}.json',data)
    return data

def inputs(data,src,cam,prior,baseline):
    m.require(m.sha(baseline/'SHA256SUMS')==PRIOR,'previous source')
    maps,meta=m.routes.prepare(data,src,cam,prior)
    other=m.load(baseline/'新图/地图.json')
    m.require(m.sha(baseline/'新图/地图.json')==m.load(baseline/'新图/冻结.json')['scene_sha'],'geometry')
    maps.update(other)
    return maps,meta

def main(data,src,cam,prior,base,out,kind,n):
    maps,meta=inputs(data,src,cam,prior,base)
    jobs=grid(kind)
    out.mkdir()
    m.write(out/'冻结.json',dict(**meta,jobs=jobs,kind=kind,code=files(),frozen_world=m.files('late'),previous=PRIOR,
       rate=25,delay_ms=60,uncertainty_ms=4,sigma_px=.10,quantum_px=1/16,period_ms=20,coordinate_digits=3,
       contact=0.24,friction_ms=1000))
    for method in sorted(set(v for s,d,v in jobs)):
        case='normal' if method=='clean' else 'common'
        p=out/method/'45'/case/case/'bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(run,[(out,maps,cam,*k) for k in jobs]))
    m.write(out/'运行.json',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),sys.argv[7],int(sys.argv[8]))
