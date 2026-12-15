"""Read-only prior mission verification, time and angle stress grids."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from collections import Counter
import numpy as np
from s2r_wheelphase.vision_trigger import records
from .vision_trigger import require,stations,markers,OFFSETS
from .vision_trial import (Rig,ORIGIN,CONDITIONS,METHODS,make_guard,exercise,
                           produce,pulse,rod,depth)
PROFILES=('single','sync','stagger')

def mission(args):
    (info,rigs,clear,block,extra),telemetry=args
    site=info['site']
    base=int(info['close_ms'])
    narrow={k:depth(r,[rod(extra)]) for k,r in rigs.items()}
    rig=Rig(info['scope'],base,clear,block,narrow)
    require(np.array_equal(clear['a'],narrow['a']),'original blind spot')
    for k in OFFSETS:
        require(np.all(clear[k]==3600),'baseline projection')
    # Each real archived simulation heartbeat is consumed at its recorded instant.
    # Healthy quiet depth is also valid when there is no pixel-level variation.
    good=make_guard(rig,'stagger',int(info['commit_ms']))
    for now,rev,valid in telemetry:
        packets=produce(rig,'healthy_static',now,OFFSETS)
        require(good.advance(now,packets,revision=rev,valid=valid)=='continue','healthy base')
    require(len(telemetry)==int(info['baseline_ticks']),'ticks')
    details=dict(**info,cells_a=clear['a'].size,cells_b=clear['b'].size,
                 rod_a_min=int(narrow['a'].min()),rod_b_min=int(narrow['b'].min()))
    cases=[dict(site=site,**exercise(rig,method,case)) for case in CONDITIONS for method in METHODS]
    plan=markers(info,clear,block)
    for mark in plan:
        trial=next(v for v in cases if v['case']==mark['case'] and v['method']=='stagger')
        require(all(trial[k]==mark[k] for k in ('stop_ms','reason','onset_ms')),'marker consistency')
        require(trial['stop_ms']<0 or trial['capture_ms']==mark['capture_ms'],'capture correspondence')
    clock=[]
    for phase in range(20):
        for width in range(1,21):
            row=dict(site=site,phase=phase,width=width)
            for method in PROFILES:
                stop=pulse(rig,method,phase,width)
                row[method]=stop-base-phase if stop>=0 else -1
            clock.append(row)
    spatial=[]
    for x in range(10):
        for y in range(10):
            dx=(x+.5)*.0025
            dy=(y+.5)*.0025
            obstacle=rod(extra,dx,dy)
            shifted={k:depth(r,[obstacle]) for k,r in rigs.items()}
            target=replace(rig,block=shifted)
            row=dict(site=site,ix=x,iy=y,dx_mm=dx*1000,dy_mm=dy*1000,
                     a_min=int(shifted['a'].min()),b_min=int(shifted['b'].min()))
            for method in PROFILES:
                stop=pulse(target,method,0,100)
                row[method]=stop-base if stop>=0 else -1
            for key in ('shift','tilt'):
                target=replace(rig,block=dict(a=shifted['a'],b=shifted[key]),
                               clear=dict(a=rig.clear['a'],b=np.full_like(shifted[key],3600)))
                stop=pulse(target,'stagger',0,100)
                row[key]=stop-base if stop>=0 else -1
            spatial.append(row)
    return details,cases,plan,clock,spatial

def inputs():
    actual={info['site']:(info,st,move,close,gap) for p,info,q,st,move,close,gap in records()}
    for row in stations(ablation=True):
        ref=row[0]
        info,st,move,close,gap=actual.pop(ref['site'])
        require(ref['scope']==info['scope'] and ref['trace_sha']==info['trace_sha'] and
              int(ref['move_ms'])==move and int(ref['close_ms'])==close and float(ref['close_gap_m'])==gap,'history')
        yield row,[(int(r[0]),int(r[7]),bool(r[6]==0)) for r in st]
    require(not actual,'leftovers')

def matrix():
    sites,details,commands,clock,space=[],[],[],[],[]
    payload=list(inputs())
    with ProcessPoolExecutor(2) as p:
        for info,cases,plan,timing,geometry in p.map(mission,payload):
            sites.append(info)
            details.extend(cases)
            commands.extend(plan)
            clock.extend(timing)
            space.extend(geometry)
    summary=[]
    for case in CONDITIONS:
        for method in METHODS:
            group=[r for r in details if r['case']==case and r['method']==method]
            require(len(group)==34 and not any(r['restarts'] for r in group),'cohort')
            summary.append(dict(case=case,method=method,n=len(group),stopped=sum(r['stop_ms']>=0 for r in group),
                missed=sum(r['miss'] for r in group),extra=sum(r['extra_hold'] for r in group),
                occupied=sum(r['reason']=='occupied' for r in group),latest=max(r['latency_ms'] for r in group)))
    return sites,details,commands,clock,space,summary
