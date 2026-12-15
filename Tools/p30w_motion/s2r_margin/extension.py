"""Only P11: repeat simulator work with explicitly synthetic service times after 529.4 s."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
from pathlib import Path
from . import late,experiment
from .late import route,m,t,paths,require


def run(job):
    o,dest,k=job
    rows=route.original(o/t.CAM)
    worst=max(v['ready_ns']-v['received_ns'] for v in rows)
    extra=dict(ready_ns=worst,received_ns=0,conversion_ns=100000,age_ns=0)
    with patch.object(route,'original',lambda _:rows+[extra]*4000):
        f=late.run if k=='late' else experiment.run_task
        return f((o,dest,'P11','sr9',k,'normal'))


def main(o,dest):
    maps,_,_,_,meta=t.inputs(o)
    dest.mkdir()
    arms=('base','both','late')
    for arm in arms:
        p=paths(dest,'normal',arm)
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    m.write(dest/'地图.json',maps)
    m.write(dest/'计划.json',dict(schedules=[['P11','sr9',k,'normal'] for k in arms],noise=meta['noise'],
        source=m.sha(Path(__file__)),measured_limit_ms=529400,synthetic_pairs=4000))
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(run,[(o,dest,k) for k in arms]))
    m.write(dest/'完成.json',results)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
