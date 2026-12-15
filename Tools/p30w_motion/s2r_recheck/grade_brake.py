"""Fit a positive forward cap in terrain simulations. Never alters a physical endpoint."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import json, sys
import numpy as np
from .grade import ps, unseen, require, sha, write
from .grade_wait import EXTRA,work
from .grade_check import assess,export

CAPS=(175,185,195)
TERRAINS=('up2','up_band','down2','down_band')
PRIOR='7965bc41f5c7fdb7e6c244c1c8155fb51251906d611a5f5f08c7b26ffdca0c3e'


def limit(command,cap):
    require(cap in CAPS,'unknown speed')
    return [min(command[0],cap/1000),command[1],command[2]]


def rank(item):
    return (item['stimulus']==4,item['strict'],-item['late'],item['complete'],item['accepted'],item['speed'])


def assess_speed(root,ref,scene,entry):
    key,terrain,sid=entry['case'],entry['terrain'],entry['id']
    extended=key not in TERRAINS
    folder=root/key
    with patch.dict(EXTRA,{key:EXTRA[terrain]}):
        r,replies,wheels=assess(root,root,entry,scene,160) if extended else assess(ref,root,entry,scene,160)
    source=ref/'加长预热'/terrain
    with np.load(folder/(sid+'.npz')) as z,np.load(source/(sid+'.npz')) as base:
        np.testing.assert_array_equal(z['warm_pose'],base['warm_pose'])
        np.testing.assert_array_equal(z['warm_rates'],base['warm_rates'])
        p,cmd,desired=z['plant'],z['command'],z['requested']
    with np.load(folder/(sid+'.contact.npz')) as z,np.load(source/(sid+'.contact.npz')) as base:
        np.testing.assert_array_equal(z['initial'],base['initial'])
    doc=json.loads((folder/(sid+'.json')).read_text())
    events=doc['events']
    trigger=doc['result']['trigger_ms']
    eligible=[]
    for e in events:
        if not e['ms']:continue
        t=e['ms']//20-1
        _,goal,h,inspect=doc['tasks'][e['requested']]
        if not inspect and np.linalg.norm(p[t,7:9])>.135 and np.linalg.norm(p[t,:2]-goal)>.75:
            eligible.append(e)
    require((eligible[0]['ms'] if eligible else None)==trigger,'missed crossing')
    first=bool(eligible and eligible[0]['requested']==0)
    speed=float(np.linalg.norm(p[trigger//20-1,7:9])) if trigger else None
    if trigger:
        require(speed>.135 and sum(e['truth'] for e in events)==11,'stimulus')
        require(not desired[trigger//20:trigger//20+110].any(),'unsafe request')
    require(desired[:,0].max()<=entry['speed']/1000+1.e-10 and cmd[:,0].max()<=entry['speed']/1000+1.e-10,'cap')
    require(np.all(np.abs(np.diff(np.vstack((np.zeros(3),cmd)),axis=0))<=[.0200001,.0200001,.0400001]),'ramp')
    r.update(terrain=terrain,speed=entry['speed'],stimulus=int(first),trigger_ms=trigger,
          peak_forward=float(cmd[:,0].max()),trigger_speed=speed,strict=int(first and r['grade_pass']),
          late=int(r['stop_ms'] is not None and r['stop_ms']>2200),case=key)
    return r,replies,wheels


def job(args):
    root,ref,scene,terrain,speed=args
    key=f'v{speed}_'+terrain
    target=root/key
    orig=ps.approach
    def capper(*inputs):
        return limit(orig(*inputs),speed)
    with patch.dict(EXTRA,{key:EXTRA[terrain]}),patch.object(ps,'approach',capper):
        item=work((scene,key,target))
    item.update(terrain=terrain,speed=speed)
    stats,_,_=assess_speed(root,ref,scene,item)
    return item,stats


def aggregate(rows,side,speed):
    found=[r for r in rows if r['terrain'].startswith(side) and r['speed']==speed]
    require(len(found)==4,'training design')
    return dict(speed=speed,side=side,**{k:sum(r[k] for r in found)
                 for k in ['stimulus','strict','late','complete','accepted']})


def run(ref,root):
    require(sha(ref/'SHA256SUMS')==PRIOR,'frozen baseline')
    for line in (ref/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(ref/name)==digest,'reference changed')
    root.mkdir()
    scenes=unseen()
    checks=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recheck/grade/learn/plan.md'
    write(root/'plan.json',dict(source=PRIOR,script=sha(Path(__file__)),design=sha(checks),
          caps_mm_s=CAPS,train=[s['id'] for s in scenes[:2]],check=[s['id'] for s in scenes[2:]],
          terrains=TERRAINS,steps='first-eligible crossing required on segment 1, original timing and checks',
          rank='all stimuli, strict successes, fewer late stops, completions, accepted, larger cap'))
    for k in TERRAINS:
        for speed in CAPS:(root/(f'v{speed}_'+k)).mkdir()
    with ProcessPoolExecutor(max_workers=8) as pool:
        fit=list(pool.map(job,[(root,ref,s,k,v) for v in CAPS for k in TERRAINS for s in scenes[:2]]))
        rows=[r for _,r in fit]
        stats=[aggregate(rows,side,v) for side in ('up','down') for v in CAPS]
        best={side:max((r for r in stats if r['side']==side),key=rank) for side in ('up','down')}
        export(root/'训练试次.csv',rows)
        write(root/'frozen.json',dict(stats=stats,best=best,training=[a for a,_ in fit],plan=sha(root/'plan.json')))
        digest=sha(root/'frozen.json')
        print('frozen',digest,best,flush=True)
        check=list(pool.map(job,[(root,ref,s,k,best['up' if k.startswith('up') else 'down']['speed'])
                         for k in TERRAINS for s in scenes[2:]]))
    require(sha(root/'frozen.json')==digest,'selection changed')
    write(root/'check.json',dict(frozen=digest,trials=[a for a,_ in check]))
    export(root/'留图试次.csv',[r for _,r in check])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
