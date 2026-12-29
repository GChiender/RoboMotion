"""Offline analytic contracts. Use existing frozen layouts and compatibility scorer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from itertools import product
import sys,json,ast
import numpy as np
from measure import tl,ROOT,rows
from preflight import Transfer,Overlay,World
import validation as val
from core_v01 import scenes
from core_v02 import rooms

def input_cases():
    path=ROOT.parents[1]/'Tools/p30w_motion/core_v02/residual_ppo.py'
    commands=next(ast.literal_eval(s.value)for s in ast.parse(path.read_text()).body if isinstance(s,ast.Assign)and getattr(s.targets[0],'id',None)=='COMMANDS')
    p=ROOT.parent/'task_p30w_core_v02/ppo/G01复核与G02拟议分组.json'
    tl.need(val.digest(p)=='856f171bb2ad143e5092c96f98447f1f6004c8dad2a906d58d30def976c84f6e','saved commands')
    secondary=tuple(map(tuple,json.loads(p.read_text())['proposal_only']['excluded_from_training']))
    tl.need(len(commands)==6 and len(secondary)==8,'archive')
    return commands+secondary

class Watched(Transfer):
    def reset(self):
        super().reset();self.n_pre=self.n_touch=0
    def step(self,*args,**kw):
        u=super().step(*args,**kw)
        self.n_pre+=np.sum(np.abs(self.pre)>=15.)
        self.n_touch+=np.sum(np.abs(u[12:,1])>=15.)
        return u

def regression(key):
    i,c=key
    first=val.simulate(*val.experiment('custom',c,3.),controller=Transfer())
    ctrl=Overlay(World().joint_range,enabled=True)
    other=val.simulate(*val.experiment('custom',c,3.),controller=ctrl)
    assert first.keys()==other.keys()
    for k,a in first.items():np.testing.assert_array_equal(a,other[k],err_msg=k)
    s=first['post_final_qvel']
    return dict(case=i,vx=c[0],vy=c[1],wz=c[2],ticks=len(first['mit']),same_fields=len(first),clips=first['saturation'][-1].sum(),wheel=(abs(first['mit'][:,12:,1])>=15).sum(),stop=int(np.linalg.norm(s[:3])<.03 and np.linalg.norm(s[3:6])<.06))

def site_case(job):
    name,room,a,path=job
    ctrl=Watched()
    row,data=rooms.exercise(name,room,a,controller=ctrl)
    overlay=Overlay(World().joint_range,enabled=True)
    row2,dup=rooms.exercise(name,room,a,controller=overlay)
    assert row==row2
    for k,v in data.items():np.testing.assert_array_equal(v,dup[k],err_msg=k)
    return dict(**row,pre=ctrl.n_pre,wheel=ctrl.n_touch,zero_exact=1,sha256=val.save(path/'rooms'/f'{name}_{a}.npz',data))

def flat_case(job):
    path,key,cmd,duration=job
    old=val.DEST,val.controller
    val.DEST=path
    try:
        val.controller=SimpleNamespace(Controller=Watched,Base=old[1].Base)
        return val.flat((key,cmd,duration))
    finally:val.DEST,val.controller=old

def run(path,workers):
    path.mkdir(exist_ok=False,parents=True)
    (path/'rooms').mkdir();(path/'compatibility').mkdir()
    with ProcessPoolExecutor(workers)as pool:
        fixed=list(pool.map(regression,enumerate(input_cases())))
        tl.table(path/'fixed.csv',fixed)
        print('fixed',len(fixed),sum(bool(r['clips'] or r['wheel'] or not r['stop'])for r in fixed),flush=True)
        jobs=val.flat_cases()+[(n,(0.,0.,0.),None)for n in ['stand','posture',*[f'B{i:02d}'for i in range(1,9)]]]
        flats=list(pool.map(flat_case,[(path,*k)for k in jobs]))
        tl.table(path/'compatibility/flat.csv',flats)
        print('flat',len(flats),'issues',[r['case']for r in flats if not r['ok']],flush=True)
        areas=scenes.layouts()
        rr=[]
        for row in pool.map(site_case,[(s,areas[s],a,path)for s,a in rooms.cases()]):
            rr.append(row)
            if len(rr)%50==0:print('rooms',len(rr),flush=True)
        tl.table(path/'rooms/rooms.csv',rr)
        issues=[(r['site'],r['action'])for r in rr if r['result']!='stopped' or r['contact'] or r['clipped_axis_steps'] or r['pre'] or r['wheel']]
        print('rooms',len(rr),'issues',len(issues),issues[:3],'min clearance',min(r['clearance_m']for r in rr))
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]))
