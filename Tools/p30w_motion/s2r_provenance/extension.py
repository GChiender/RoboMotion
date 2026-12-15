"""Complete the 80 ordinary maps with the same simulated policy and 0.1 mm veto."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import trials,supplement
from .trials import m

def jobs(maps):
    assert set(trials.CLEAN)<=set(maps) and len(maps)==80
    return [(4,s,'sr9','clean') for s in sorted(set(maps)-set(trials.CLEAN))]

def files():
    code=supplement.files()
    for p in [Path(__file__),trials.PLAN.with_name('full.md')]:
        code[str(p.relative_to(m.g.ROOT))]=m.sha(p)
    return code

def main(data,src,cam,prior,base,out,n):
    maps,meta=trials.inputs(data,src,cam,prior,base)
    tasks=jobs(maps)
    out.mkdir()
    m.write(out/'冻结.json',dict(**meta,jobs=tasks,code=files(),frozen_world=m.files('late'),previous=trials.PRIOR))
    p=out/'4/clean/45/normal/normal/bounded'
    (p/'DW/ramp').mkdir(parents=True)
    m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(supplement.run,[(out,maps,cam,*k) for k in tasks]))
    m.write(out/'运行.json',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
