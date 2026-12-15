"""Counterfactual map scarcity at frozen shutter times. A pure replay; no physics feedback."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from .land import CALIBRATION, GeometryGate
from .land_audit import count
from .land_camera import render
from .land_replay import (
    DEFAULT_SEED, HOLD_SET, read, records, need, read_at, decide, csv_write, digest,
)


def bare(scene):
    return dict(scene,boxes=[])


def parallel():
    scene=dict(size=[30.,3.],boxes=[])
    gate=GeometryGate(scene)
    rows=[]
    for x in range(10,20):
        for dx in (.02,.11):
            goal=(float(x),1.50,0.)
            stamp=x*1000+int(dx*1000)
            frame=render(scene,stamp,[x+dx,1.49,.56,1.,0.,0.,0.],seed=DEFAULT_SEED)
            verdict=gate.check(stamp+100,frame,goal,goal)
            rows.append(dict(goal_x=x,offset_x_m=dx,valid=dx<=.08,**verdict))
    return rows


def one(job):
    e,room,z,empty,prior,goal=job
    rows=[]
    for condition,scene,depth in [('empty',bare(room),empty),('removed',room,empty),
                                   ('unmapped',bare(room),z)]:
        gate=GeometryGate(scene)
        frame=dict(stamp_ms=e['now_ms']-100,depth_mm=depth,calibration=CALIBRATION)
        decision=decide(gate,e['now_ms'],frame,prior,goal,e['old_accept'],0.,
                        e['group']!='goal_init')
        rows.append(dict(event=e['event'],group=e['group'],condition=condition,
                         **{k:decision[k] for k in ('accepted','discharge','reason','conflict',
                                   'valid_points','inliers','x_support','y_support','residual_mm')}))
    return rows


def analyze(src,out,workers):
    maps=read(out/'地图.json')
    events=read(out/'回执提议.json')
    files=read(out/'原件.json')
    alt=[]
    for t in records(out/'逐圈来源.csv'):
        path=src/t['trace']
        need(digest(path)==files[t['trace']],'changed input')
        with np.load(path,allow_pickle=False) as a:
            plant=a['plant']
        for e in events:
            if e['trial']!=int(t['trial']):continue
            i=e['event']
            need(i==len(alt),'shutter mismatch')
            stamp=e['now_ms']-100
            q,_=read_at(plant,None,stamp)
            frame=render(bare(maps[e['sid']]),stamp,q,seed=DEFAULT_SEED+i)
            alt.append(frame['depth_mm'])
    with np.load(out/'观测.npz',allow_pickle=False) as a:
        z,prior,goal=(a[k][::2] for k in ('depth_mm','prior','goal'))
    jobs=[(e,maps[e['sid']],z[i],alt[i],prior[i],goal[i]) for i,e in enumerate(events)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for batch in pool.map(one,jobs,chunksize=8) for r in batch]
    truth=read(out/'裁判.json')
    for r in rows:r['valid']=truth[r['event']]['valid']
    table=[]
    for g in (*HOLD_SET,'goal_init'):
        for cond in ('empty','removed','unmapped'):
            selected=[r for r in rows if r['group']==g and r['condition']==cond]
            for mode in ('accepted','discharge'):
                if mode=='discharge' and g=='goal_init':continue
                table.append(dict(group=g,condition=cond,decision=mode,**count(selected,mode)))
    return np.stack(alt),{'平行走廊.csv':parallel(),'设施变化.csv':table,'设施变化逐条.csv':rows}


def main():
    action,out,src,workers=sys.argv[1:]
    out=Path(out)
    z,files=analyze(Path(src),out,int(workers))
    dest=out/'空场观测.npz'
    if action=='run':
        with dest.open('xb') as f:np.savez_compressed(f,depth_mm=z)
        for name,data in files.items():csv_write(out/name,data)
    elif action=='verify':
        with np.load(dest,allow_pickle=False) as a:np.testing.assert_array_equal(z,a['depth_mm'])
        for name,data in files.items():
            expected=[{k:str(v) if v is not None else '' for k,v in row.items()} for row in data]
            need(records(out/name)==expected,'changed '+name)
    else:raise ValueError('bad action')
    print(action,z.shape,{k:len(v) for k,v in files.items()})


if __name__=='__main__':main()
