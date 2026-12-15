"""Local P30W controller comparison. Runs the prior coupled mission with a different zero-speed observer."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_horizon import trials as t
from s2r_mission.branch import m,g,read,require
from . import control

SITES=('P04','P19','P129','P31','P46','P69','P11')
PROBES=SITES+('P01','P38','P82')
FAULT=('P04','P19','P129','P69')
HISTORY='视觉/跨步复核01'


def list_jobs(name,maps):
    if name=='development':
        return ([(s,'sr9','both','normal') for s in PROBES]+
            [(s,'sr9',k,'normal') for s in SITES if s!='P11' for k in ('roll','yaw')]+
            [(s,'sr9','both','normal') for s in sorted(set(maps)-set(PROBES))])
    if name=='stress':
        return [(s,'fit1',k,'normal') for s in PROBES for k in ('base','both')]+[
            (s,'sr9',k,case) for s in FAULT for k in ('base','both') for case in ('common','common_slow')]
    raise ValueError('experiment')


def paths(dest,case,arm):
    return dest/arm/'45'/case/('normal' if case=='normal' else 'common')/'bounded'


def run_task(job):
    o,dest,site,dyn,arm,case=job
    folder=dest/arm
    klass=m.watch.Bounded if arm=='base' else control.controller(arm)
    with m.scenario('lens'),patch.object(m.watch,'Bounded',klass):
        rec=m.routes.old.run((folder/'45',o/t.CAM,site,'DW',dyn,case))
    row=rec['row']
    result=dict(site=site,model=dyn,arm=arm,case=case,entry=rec)
    m.write(folder/f'{site}_{dyn}_{case}.json',result)
    print('done',site,dyn,arm,case,row['reason'],flush=True)
    return result


def setup(o,dest,name):
    maps,_,_,_,meta=t.inputs(o)
    orig=o/HISTORY
    require(maps==m.load(orig/'任务/地图.json') and len(set(s['hash'] for s in maps.values()))==124,'sites')
    grid=list_jobs(name,maps)
    require(len(grid)==len(set(grid)),'duplicates')
    dest.mkdir()
    m.write(dest/'地图.json',maps)
    for k,c in sorted(set((a,case) for s,d,a,case in grid)):
        directory=paths(dest,c,k)
        (directory/'DW/ramp').mkdir(parents=True)
        m.write(directory/'地图.json',maps)
    m.write(dest/'计划.json',dict(schedules=grid,previous=m.sha(orig/'SHA256SUMS'),
          source=m.sha(Path(__file__)),controller=m.sha(Path(control.__file__)),noise=meta['noise'],
          simulation_only=True))
    return grid


def main(o,dest,name,count):
    require(1<=count<=24,'workers')
    jobs=setup(o,dest,name)
    with ProcessPoolExecutor(count) as pool:
        results=list(pool.map(run_task,[(o,dest,*j) for j in jobs]))
    m.write(dest/'完成.json',results)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
