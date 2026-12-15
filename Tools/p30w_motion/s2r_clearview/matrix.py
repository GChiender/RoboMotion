"""Static subdivision of the first route segment. Preserve all other tasks and clocks."""
import sys
from pathlib import Path
from . import experiment as sim
from .experiment import old,sha,require,HERE

def cases():
    data,jobs=sim.select('matrix')
    require(len(jobs)==160,'roster')
    for batch,d in data.items():
        cfg=d['cfg']
        for site in set(j[2] for j in jobs if j[0]==batch):
            original=cfg['closures'][site]['legs']
            route=old.split.route(cfg,site)
            require(route['legs'][0][1:]==original[0] and route['legs'][1:]==original[1:],'different route')
            cfg['closures'][site]=route
    return data,jobs

def stamps():
    return {f.name:sha(f) for f in [HERE/'首段计划.md',Path(__file__)]}

if __name__=='__main__':
    sim.launch(Path(sys.argv[1]),int(sys.argv[2]),*cases(),'matrix',stamps())
