"""Independently reconstruct exposures and observation times before rescoring all physics."""
from pathlib import Path
import sys,json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_unified import run,check,resume,resume_check,long_check
from . import audit
from s2r_unified.audit import sha,require,save
from s2r_linkbudget.source_run import RAW,SETS,PINS,read
from s2r_camloop.timing import source
from s2r_recovery.simulate import CAM,route
from s2r_gapstudy.review import read as rows
from . import capture,half,clock,measured
from .trial import JOBS

MS=10**6
@lru_cache(None)
def independent(hz):
    require(hz in (15,30,'v10'),'profile')
    if hz=='v10': # V10 uses the 15 Hz camera schedule and the paired slower measured duration.
        data=rows(clock.HERE.parent/'gpu/正式/逐对.csv')
        durations={}
        for r in data:
            i=int(r['seq'])
            if i>=4473 and r['arm'] in ('splitB1','splitB2'):
                durations[i]=max(int(r['service_ns']),durations.get(i,0))
    stride=1 if hz==30 else 2
    raw=read(RAW/SETS['B'][0]/'同步影像/video2/0000001.jsonl',pin=PINS['video2/0000001.jsonl'])
    data=[json.loads(s) for s in raw.splitlines()][6:]
    stamps=np.array([r['v4l2_mono_ns'] for r in data])
    dq=np.array([r['board_dequeue_mono_ns'] for r in data])-stamps
    tr=np.asarray(source()[7:])
    table=route.original(CAM)[7:]
    capacity=3 if hz==30 else 2
    free=[-1]*capacity
    history=[]
    ordered=output=available=-1000*MS
    for i in range(20000):
        cycle,j=divmod(i*stride,len(data)-1)
        k=i%len(tr)
        t=int(stamps[j]-stamps[0]+cycle*(stamps[-1]-stamps[0])+tr[0,0]-tr[0,1])
        r=t+int(tr[k,1]-tr[k,0])
        dequeue=max(t+int(dq[j]),r+int(dq[j+1]))
        work=table[k]['ready_ns']-table[k]['received_ns']
        network=10*MS if hz==15 else table[k]['age_ns']-work-int(max(tr[k,2:])-tr[k,0])
        if hz=='v10':work=durations[4473+i%576]
        available=max(available,dequeue+network)
        finish=max(available,min(free))+work
        free.remove(min(free));free.append(finish)
        ordered=max(finish,ordered)+4*MS
        output=max(ordered,output+20*MS)
        history.append((i+7,t,r,dequeue,output,table[k]['conversion_ns']))
        if r>540000*MS:break
    table=np.asarray(history)
    actual={30:clock.schedule,15:half.timeline,'v10':measured.timeline}[hz]
    require(np.array_equal(table,np.array(list(actual('rx20').values()))),'independent pair clock')
    return table

base_wait=check.wait_proof
def audit_wait(root,tag,v,g,pairs,doc):
    f=root/'单穿/pause.npz'
    with np.load(f) as z:h=z['history']
    if h.size:return base_wait(root,tag,v,g,pairs,doc)
    require(h.shape==(0,7) and capture.rejected(doc) and not doc['restarts'] and not doc['checks']
            and not np.any(v[v[:,18]==1,17]),'empty receipt')
    return dict(deferred=[],wait_sha=sha(f),wait_ticks=0,timeout_ms=None,motion_allowed_ms=None,graph_held_ms=0)

def score(job):
    base,hz,s,k=job
    folder=base/'试验'/k/'4/ok'/s
    def profile(name):
        require(name=='rx20','profile')
        return independent(hz)
    context={30:capture,15:half,'v10':measured}[hz]
    with context.register(s,k),resume.settings(),patch.object(audit,'registration',run.registration),patch.multiple(
         check,setup=resume_check.setup,periods=long_check.lagged,profile=profile,wait_proof=audit_wait):
        row,cross,visits=audit.score(base,s,k)
    ref=next(r for r in rows(clock.PREVIOUS/'巡检/执行.csv') if r['site']==s)
    require(ref['shape_sha256']==row['shape_sha256'] and ref['route_sha']==row['route_sha'],'scene')
    with np.load(folder/'单穿/unified.npz') as z:g=z['received']
    with np.load(folder/'单穿/camera.npz') as z:q=z['pairs'];ex=z['exposure']
    require(not row['fault_ms'] or row['reason'] in ('camera_stuck','hold_timeout','bay_observation','camera_restart'),'reason')
    duplicate={}
    if row['reason']=='camera_stuck':
        i=int(np.flatnonzero(g[:,11])[0]);side=int(g[i,11])
        require(g[i,0]==row['fault_ms'] and i>=2,'trigger')
        elapsed=(q[i,1]-q[i-2,1])/MS
        delta=g[i,3:6]-g[i-2,3:6]
        j=2*i+(1 if side==2 else 0)
        travel=float(np.linalg.norm(ex[j,6:9]-ex[j-4,6:9]))
        with np.load(next(folder.rglob('*-rgb.npz'))) as z:pixels=z['rgb']
        repeat=all(np.array_equal(pixels[j],pixels[j-k]) for k in [2,4])
        duplicate=dict(site=s,hz=30 if hz==30 else 15,ms=row['fault_ms'],side=side,serial=int(g[i,1]),period=row['period'],
                       sample_ms=float(elapsed),moving=int(g[i,7]),three_same=int(repeat),odom_mm=float(np.linalg.norm(delta[:2])*1000),
                       yaw_deg=float(np.rad2deg(delta[2])),pose_mm=travel*1000,stop=row['stop_ms'],restarts=row['restarts'])
    row.update(hz=30 if hz==30 else 15,previous=ref['trace'],prior_stop=int(ref['stop_ms']),prior_return_mm=float(ref['home_mm']))
    return row,cross,visits,duplicate
def main(base,hz,dest,sites=()):
    selected=[(base,hz,s,k) for s,k in JOBS if not sites or s in sites]
    data=[]
    with ProcessPoolExecutor(min(8,len(selected))) as pool:
        for row in pool.map(score,selected):
            print(row[0]['site'],row[0]['reason'],row[0]['checked'],flush=True)
            data.append(row)
    dest.mkdir()
    for name,values in [('执行',[x for x,c,v,d in data]),('到站',[w for x,c,v,d in data for w in v]),
                        ('横穿',[c for x,c,v,d in data if c]),('重复',[d for x,c,v,d in data if d])]:
        if values:save(dest,name,values)
if __name__=='__main__':main(Path(sys.argv[1]),('v10' if sys.argv[2]=='v10' else int(sys.argv[2])),Path(sys.argv[3]),sys.argv[4:])
