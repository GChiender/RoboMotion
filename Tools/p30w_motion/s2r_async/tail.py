"""Separate P11 sensitivity after the measured series. Never loop actual frames."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from . import route


def once(job):
    source,cam,maps,out,model=job
    data=route.original(cam)
    worst=max(v['ready_ns']-v['received_ns'] for v in data)
    fake=dict(ready_ns=worst,received_ns=0,conversion_ns=100000)
    with patch.object(route,'original',lambda _:data+[fake]*4000):
        result=route.run((out,cam,maps,'P11',model,'goal','normal'))
    old=source/result['folder']
    before=route.load(old/'case.json')
    route.require(before['fault']=='trace_end','intended comparison')
    n=530000-600
    file=Path(result['folder'])/result['name']/'trace.npz'
    with np.load(source/file) as a,np.load(out/file) as b:
        for key in ('command','requested','plant','mit','observations'):
            np.testing.assert_array_equal(a[key][:n//20],b[key][:n//20])
    return dict(**result,synthetic_after_ms=n,post_host_ns=worst,guard_ns=100000,
                before_sha256=route.sha(source/file))


def run(cam,maps,src,out):
    route.mission.offline()
    out.mkdir()
    (out/'goal').mkdir()
    route.require(route.sha(maps)==route.mission.MAPS,'map')
    with ProcessPoolExecutor(2) as pool:
        r=list(pool.map(once,[(src/'goal',cam,maps,out/'goal',k) for k in route.mission.DYNAMICS]))
    route.write(out/'results.json',r)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
