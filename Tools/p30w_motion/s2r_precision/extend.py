from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
from . import matrix as m,drag_run as trial

def jobs(maps):
    ids=sorted(set(maps)-set(trial.GRID))
    m.require(len(ids)==54,'cohort')
    return [(s,'sr9','normal') for s in ids]

def files():
    return dict(trial.files(),**{str(n.relative_to(m.g.ROOT)):m.sha(n) for n in [Path(__file__),m.TEST/'extended.md']})

def main(data,src,cam,prior,prev,dest,n):
    layouts,meta=m.routes.prepare(data,src,cam,prior)
    m.require(m.sha(prev/'SHA256SUMS')==m.OLD,'previous')
    batch=jobs(layouts)
    dest.mkdir()
    m.write(dest/'冻结.json',dict(**meta,jobs=batch,files=files(),mode='drag',split='extended',
                previous=m.OLD,sensor=m.land.CALIBRATION,extrinsic_deg=45,delay_ms=100))
    path=dest/'45/normal/normal/bounded'
    (path/'DW/ramp').mkdir(parents=True)
    m.write(path/'地图.json',layouts)
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(trial.run,[(dest,cam,k) for k,_,_ in batch]))
    m.write(dest/'运行.json',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
