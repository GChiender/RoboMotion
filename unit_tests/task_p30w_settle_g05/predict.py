"""Deceleration with strictly causal velocity look-ahead. No change after release."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np,sys
from closest import *
from core_v03.controller import _smooth
from measure import sim,tl,ROOT

class Preview(AimPlan):
    style='plain'
    def next(self,omega,gravity,*,cancel=False):
        x=super().next(omega,gravity,cancel=cancel)
        if not x:return 0.
        rate=max(0.,self.last*self.sign)
        rem=self.sign*(self.target-self.angle)
        if self.style=='plain':return x
        law,t=self.style.split('_')
        h=int(t)*DT
        if law=='square':
            d=max(0.,(rate**2-LOW**2)/(2*5))
        elif law=='plant':
            d=brake_arc(rate)
        elif law=='slope':
            d=h*max(0.,rate-LOW)
        elif law=='delay':
            d=h*rate
        elif law=='capped':
            d=h*rate*_smooth((abs(x)-LOW)/self.ceiling)
        elif law=='path':
            d=h*min(rate,self.ceiling)
        else:
            raise ValueError(law)
        return self.sign*np.clip((rem-d)/self.horizon,self.terminal,self.ceiling)

def task(job):
    s,key=job
    Preview.style=s
    try:return dict(law=s,**angle(key,Profile,Preview))
    except Exception as e:
        print(job,repr(e));return None

def compare(path,names,keys,fn=task,workers=17):
    with ProcessPoolExecutor(workers)as p:
        rs=list(p.map(fn,product(names,keys)))
    tl.table(path,[r for r in rs if r])
    for label in names:
        a=[r for r in rs if r and r['law']==label]
        if not a:continue
        print(label,len(a),'bad',sum(bool(abs(r['error'])>2 or not r['quiet500'] or r['pre'] or r['clips'] or r['wheel'] or r['status']!='released' or max(r['cycle_wz'],r['cycle_psi_dot'])>1.3)for r in a),'max',*[round(max(abs(r[k])for r in a),3)for k in ('error','tail_deg','cycle_psi_dot','clips','pre')], 'mean',round(np.mean([abs(d['error'])for d in a]),3))

def subset():
    return list(product(['both','angle'],[.5,.9],[-1.3],[152,167],[14,19]))+list(product(['angle','both'],[.7,.9],[1.3],[152],[14,26]))+[('angle',.9,1.3,150,m)for m in (75,100,175,200)]+list(product(['both'],[.5,.7,.9],[-1.3,1.3],[159],[50,150]))
if __name__=='__main__':
    names=['plain','square_1','plant_1']+[f'{s}_{t}'for s in ('slope','delay','capped')for t in (1,2,4)]
    compare(ROOT/sys.argv[1],names,subset())
