"""Offline full-route tests from the verified P30W surrogate. No remote IO."""
from pathlib import Path
import traceback
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_drift.run import load,write,sha,g,require
from s2r_drift import recheck as old
from . import mount

TEST=g.ROOT/'unit_tests/task_p30w_s2r_corridor/main'
PRIORITY=('P24','P25','P47','P66')

def grid(maps):
    order=sorted(maps,key=lambda site:(site not in PRIORITY,site))
    return [(site,model,deg) for site in order for model in
            (('sr9','fit1') if site in PRIORITY else ('sr9',)) for deg in (0,45)]


def trial(job):
    root,cam,site,model,deg=job
    path=root/str(deg)
    try:
        with mount.mount(deg):
            entry=old.run((path,cam,site,'DW',model,'normal'))
        record=dict(deg=deg,entry=entry)
    except Exception:
        record=dict(deg=deg,site=site,model=model,error=traceback.format_exc())
        print(record,flush=True)
    write(path/f'{site}_{model}.json',record)
    return record


def prepare(data,source,cam,prior):
    g.d.offline()
    noise,timing=old.s.idle(data)
    old.s.NOISE=np.tile(noise,(4,1))
    old.s.m.parent.route.original(cam)
    design=load(prior/'持续检查/冻结.json')
    for name,h in design['code'].items():
        require(sha(Path(old.__file__).with_name(name))==h,'modified '+name)
    require(design['source']==sha(data) and sha(source/'SHA256SUMS')==old.s.m.OLD,'data')
    maps=load(source/'全部地图.json')
    require(len(maps)==len(set(m['hash'] for m in maps.values()))==70,'maps')
    return maps,dict(noise_ticks=len(noise),periods=4,source=sha(data),evidence=timing,
       predecessor=sha(prior/'持续检查/冻结.json'),geometry=sha(source/'全部地图.json'),
       previous_code=design['code'],camera=old.s.m.parent.route.MANIFEST)


def main(data,source,cam,prior,out,workers):
    maps,info=prepare(data,source,cam,prior)
    jobs=grid(maps)
    require(len(jobs)==len(set(jobs))==148,'design')
    out.mkdir()
    for deg in (0,45):
        folder=out/str(deg)/'normal/normal/bounded'
        (folder/'DW/ramp').mkdir(parents=True)
        write(folder/'地图.json',maps)
    write(out/'冻结.json',dict(**info,grid=jobs,plan=sha(TEST/'plan.md'),surface='DW',
            script=sha(Path(__file__)),mount=sha(Path(mount.__file__))))
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(trial,[(out,cam,*j) for j in jobs]))
    write(out/'运行.json',rows)
    require(not any('error' in r for r in rows),'check individual errors')


if __name__=='__main__':main(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
