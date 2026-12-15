"""Independent damping candidate under the preceding virtual 110 degree camera."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
from . import matrix as m,drag
from .matrix import load,write,sha,require,watch,mount,routes

GRID=['P04','P19','P42','P01','P24','P25','P33','P36','P38','P47','P66','P84','P90','P31','P46','P69']

def files():
    return {str(n.relative_to(m.g.ROOT)):sha(n) for n in [Path(__file__),Path(drag.__file__),m.TEST/'drag.md',
        Path(mount.__file__),Path(routes.__file__),Path(watch.__file__),Path(routes.old.__file__)]}

def run(job):
    base,cam,site=job
    with patch.object(watch,'Bounded',drag.Drag),mount.mount(45):
        entry=routes.old.run((base/'45',cam,site,'DW','sr9','normal'))
    out=dict(entry=entry,mode='drag',calibration=m.land.CALIBRATION)
    write(base/f'{site}_sr9_normal.json',out)
    return out

def main(data,source,cam,prior,prev,dest,workers):
    layouts,meta=routes.prepare(data,source,cam,prior)
    require(sha(prev/'SHA256SUMS')==m.OLD and len(GRID)==len(set(GRID))==16,'grid')
    dest.mkdir()
    write(dest/'冻结.json',dict(**meta,jobs=[(k,'sr9','normal') for k in GRID],files=files(),mode='drag',
            previous=m.OLD,sensor=m.land.CALIBRATION,extrinsic_deg=45,delay_ms=100))
    folder=dest/'45/normal/normal/bounded'
    (folder/'DW/ramp').mkdir(parents=True)
    write(folder/'地图.json',layouts)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(run,[(dest,cam,k) for k in GRID]))
    write(dest/'运行.json',rows)

if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
