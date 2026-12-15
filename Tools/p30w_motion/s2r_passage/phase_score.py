"""Registered main-vs-early encounters. Empty path substitutions are geometry only."""
from pathlib import Path
import sys
import numpy as np
from .phase import design,HERE
from .study import load,sha,require
from .audit import save
from .verdict import read
from s2r_async.ground_score import yaw


def inside(x,y,angle,px,py):
    dx,dy=px-x,py-y
    a,b=np.cos(angle),np.sin(angle)
    front=np.round(a*dx+b*dy,2)
    across=np.round(a*dy-b*dx,2)
    return (front>=-.40)&(front<=1.90)&(np.abs(across)<=.84)


def lookup(folder):
    src=read(folder/'核验/任务.csv')
    return {(v['site'],v['kind']):v for v in src}


def positions(root,folder,r):
    f=root/folder/r['kind']/r['arm']/(r['site']+'-body.npz')
    require(sha(f)==r['pose'] and sha(root/r['source'])==r['trace'],'body')
    with np.load(f) as z:q=z['q']
    require(len(q)==28001,'timing')
    return q[:,0],q[:,1],yaw(q)


def measure(root,folder,s,k,r,empty,label):
    v=float(r['speed'])
    p=positions(root,folder,r)
    times=np.arange(len(p[0]))*.5
    age=times-float(r['expected_ms'])
    present=(age>=0)&(age<=4000/v)
    px=2.6
    py=4+int(r['side'])*(-2+age*v/1000)
    occupied=present&inside(*p,px,py)
    old=present&inside(*empty,px,py)
    moved=present&inside(p[0],p[1],empty[2],px,py)
    clock=np.flatnonzero(occupied)
    start=float(times[clock[0]]) if len(clock) else None
    require(start==(float(r['entry_ms']) if r['entry_ms'] else None) and float(r['occupied_ms'])==.5*len(clock),'control clock')
    alarm=int(r['alarm_ms']) if r['alarm_ms'] else None
    if alarm:
        require(all(np.array_equal(a[:2*alarm+1],b[:2*alarm+1]) for a,b in zip(p,empty)),'prefix')
    def deg(arr,t):return float(np.rad2deg(arr[2][int(2*t)])) if t is not None else None
    return dict(site=s,kind=k,condition=label,speed=v,side=int(r['side']),appeared=float(r['expected_ms']),
                alarm=alarm,start=start,lead_ms=(start-alarm if start is not None and alarm else None),
                alarm_deg=deg(p,alarm),entry_deg=deg(p,start),empty_deg=deg(empty,start),stable_margin_ms=r['stable_margin_ms'],
                entered=int(occupied.any()),duration_ms=.5*len(clock),empty_ms=.5*int(old.sum()),
                heading_only_ms=.5*int(moved.sum()),gap_mm=r['gap_mm'],overlap_ms=r['overlap_ms'],
                usable=int(r['usable']),returned=int(r['strict']),trace=r['trace'])


def compare(root,out):
    cfg,_=design()
    require(load(root/'相位/设计.json')==cfg,'layout')
    current=lookup(root);orig=lookup(HERE)
    result=[];pairs=[]
    require(len(current)==48 and len(orig)==400,'coverage')
    for s,k,_ in cfg['jobs']:
        baseline=orig[s,k]
        new=current[s,k]
        if k=='avoid_clear':
            require(all(baseline[key]==new[key] for key in ('pose','trace','gate_sha','usable','signed','end_ms')),'empty')
            continue
        empty=positions(root,'相位',current[s,'avoid_clear'])
        base=measure(HERE,'实验',s,k,baseline,empty,'original')
        early=measure(root,'相位',s,k,new,empty,'fixed')
        require(early['appeared']==4600 and base['side']==early['side'] and early['speed']==base['speed'],'match')
        result.extend([base,early])
        pairs.append(dict(site=s,kind=k,speed=early['speed'],shift_ms=4600-base['appeared'],before=base['usable'],after=early['usable'],
                entry_change=early['entered']-base['entered'],gain=early['usable']-base['usable']))
    out.mkdir()
    save(out,'逐项',result);save(out,'配对',pairs)
    for label in ('original','fixed'):
        for speed in (.8,1.25):
            g=[v for v in result if v['condition']==label and v['speed']==speed]
            require(len(g)==16,'cohort')
            print(label,speed,'pass',sum(r['usable'] for r in g),'return',sum(r['returned'] for r in g),
                'entered',sum(r['entered'] for r in g),'overlap',sum(float(r['overlap_ms'])>0 for r in g),
                'empty',sum(r['empty_ms']>0 for r in g),'sub_angle',sum(r['heading_only_ms']>0 for r in g))


if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]))
