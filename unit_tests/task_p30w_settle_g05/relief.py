"""Separate the front/back hip mode from the other 3 hip components before release."""
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from hold_guard import Guard
from time_band import trial,problem,ROOT,tl,rows,Plan,run
import numpy as np
from core_v03.controller import FORE,LOW,MID,DT,Q_STAND,_smooth
from core_v03.settling import hip_reference

class Unwind(Guard):
    family='guard'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if not (self.braking and command[2] and self.family!='guard'):return u
        via,portion=self.family.split('_')
        speed=abs(self.velocity[2])
        share=self.weight
        if portion=='full':share=1.-_smooth((speed-LOW)/(self.ceiling-LOW))
        if portion=='late':share=1.-_smooth((speed-LOW)/(MID-LOW))
        if portion=='slow':share=1.-_smooth((speed-MID)/(self.ceiling-MID))
        if portion=='rate':share=1.-speed/self.ceiling
        if portion=='request':share=1.-_smooth((abs(command[2])-LOW)/(self.ceiling-LOW))
        hips=u[:4,0]
        ref=hips-Q_STAND[:4]
        error=q[:4]-Q_STAND[:4]
        if via=='com':hips-=share*FORE*(FORE@ref)/4
        if via=='halves':hips-=share*FORE*(FORE@ref)/8
        if via=='all':hips-=share*ref
        if via=='lead':hips-=share*FORE*(FORE@(ref+(u[:4,4]/u[:4,3])*dq[:4]))/4
        if via=='permit':hips-=share*FORE*(FORE@(ref-error))/4
        if via=='track':hips-=share*FORE*(FORE@(ref+error))/4
        return u

def problems():
    cases=[]
    for path in ['band/sweep.csv','held/add.csv','band/joints.csv']:
        for r in rows(ROOT/path):
            if int(r['clips']) or max(abs(float(r[k]))for k in ('error','short_error'))>2:
                cases.append((r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m'])))
    cases+=[('angle',.9,1.3,150,175),('both',.5,-1.3,161,50)]
    return list(dict.fromkeys(cases))

def execute(value):
    arg,k=value
    Unwind.family=arg
    d=trial(k,Unwind)
    return dict(config=arg,issue=int(problem(d)),**d)

def compare(path,keys,names,fn=execute,cpus=14):
    with ProcessPoolExecutor(cpus)as p:
        data=[]
        for row in p.map(fn,product(names,keys)):
            data.append(row)
            if len(data)%len(keys)==0:
                l=data[-len(keys):]
                ss=[r for r in l if r['status']=='released']
                print(row['config'],len(ss),sum(r['issue']for r in l),*(round(max(abs(r[k])for r in ss),4)for k in ['short_error','error','tail_deg','drift_after_1500_deg','cycle_wz','cycle_psi_dot','clips','cycle_rl_n','cycle_rl_20n']),flush=True)
    tl.table(path,sorted(data,key=lambda d:d['status']!='released'))

if __name__=='__main__':
    names=['guard']+[via+'_'+portion for via in ('com','all','halves','track','lead','permit')for portion in ('base','full','slow')]
    compare(ROOT/sys.argv[1],problems(),sys.argv[2:] or names)
