"""Prospective synthetic layout test. All three policies are fixed before any simulation here."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import matrix as m,rooms,drag_run

VARIANTS=('standard','lens','drag')

def sources():
    f={**m.files('lens'),**drag_run.files()}
    for path in [Path(__file__),Path(rooms.__file__),m.TEST/'extended.md']:
        f[str(path.relative_to(m.g.ROOT))]=m.sha(path)
    return f

def grid(layouts):
    return [(k,v) for k in layouts for v in VARIANTS]

def evaluate(job):
    root,cam,site,v=job
    dest=root/v
    if v=='drag':return drag_run.run((dest,cam,site))
    if v=='lens':return m.one((dest,cam,v,site,'sr9','normal'))
    m.require(v=='standard','mode')
    with m.mount.mount(45):
        entry=m.routes.old.run((dest/'45',cam,site,'DW','sr9','normal'))
    item=dict(entry=entry,mode=v,calibration=m.land.CALIBRATION)
    m.write(dest/f'{site}_sr9_normal.json',item)
    return item

def main(data,source,cam,prior,dest,workers):
    old,params=m.routes.prepare(data,source,cam,prior)
    maps=rooms.novel(old)
    jobs=grid(maps)
    dest.mkdir()
    m.write(dest/'地图.json',maps)
    m.write(dest/'冻结.json',dict(**params,jobs=jobs,files=sources(),scene_sha=m.sha(dest/'地图.json'),
            mount_deg=45,surface='DW',model='sr9',seed=871))
    for v in VARIANTS:
        path=dest/v/'45/normal/normal/bounded'
        (path/'DW/ramp').mkdir(parents=True)
        m.write(path/'地图.json',maps)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(evaluate,[(dest,cam,*x) for x in jobs]))
    m.write(dest/'运行.json',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
