"""Matched histories and actual one-tick neighbours, never treating 107 to 125 as 1 tick."""
from measure import ROOT,rows,tl
from core_v03 import idle
from extra_gap import matrix
from check_grid import batch
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import numpy as np,sys

class Original(idle.Controller):
    def _balance(self,u,*args):
        self.pre=u[12:,1].copy()
        return super()._balance(u,*args)
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        self.command_ref=command[2]
        self.pre=np.zeros(4)
        return super().step(omega,gravity,q,dq,command,mode)

def supplement(path,workers):
    jobs=[(key,rr[k:k+16],Original,'v037')for key,rr in matrix()for k in range(0,len(rr),16)]
    with ProcessPoolExecutor(workers)as pool:
        baseline=[]
        for i,s in enumerate(pool.map(batch,jobs)):
            baseline.extend(s)
            if i%50==0:print('raw',len(baseline),flush=True)
    tl.table(path/'fir_v037.csv',baseline)

def identity(r):
    return (r['shape'],float(r['w']),int(r['n']),int(r['sign']),int(r.get('m',150)),int(r['pause']))

def reference(path):
    older=ROOT.parent/'task_p30w_core_v03/development/fade01'
    old=[r for f in ('original','phase')for r in rows(older/(f+'_trials.csv')) if r['variant']=='v037']
    assert len(old)==3612 and all(r['ok']=='True'for r in old)
    old+=rows(path/'fir_v037.csv')
    x={identity(r):float(r['second_deg']) for r in old}
    assert len(x)==len(old)==5316
    saved=rows(ROOT.parent/'task_p30w_pre_g05/result/整形重启.csv')
    assert len(saved)==96
    for r in saved:
        k=identity({**r,'shape':'smooth','pause':r['zero_gap']})
        np.testing.assert_allclose(x[k],float(r['final_deg']),atol=1e-8,rtol=0)
    return x

def compare(path):
    old=reference(path)
    new={identity(r):float(r['second_deg']) for f in ('full','extended')for r in rows(path/(f+'.csv'))}
    assert len(new)==5316 and set(new)==set(old)
    data=[]
    names='shape speed first sign second gap'.split()
    for k in sorted(new):
        other=k[:-1]+(k[-1]+1,)
        if other in new:
            data.append(dict(**dict(zip(names,k)),v037=old[k],candidate=new[k],v037_next=old[other],candidate_next=new[other],
                    v037_delta=old[other]-old[k],candidate_delta=new[other]-new[k]))
    return data

def contrasts(data):
    bands=[]
    for shape in ('step','cosine','smooth'):
        for key in ('74to75','adjacent'):
            keep=[d for d in data if d['shape']==shape and (d['gap']==74 or key=='adjacent')]
            r=dict(shape=shape,selection=key,pairs=len(keep))
            for mode in ('v037','candidate'):
                field=mode+'_delta'
                a=max(keep,key=lambda d:abs(d[field]))
                r[mode+'_max']=abs(a[field]);r[mode+'_mean']=np.mean([abs(d[field])for d in keep])
                r[mode+'_key']=' '.join(str(a[s]) for s in ('speed','first','sign','second','gap'))
            bands.append(r)
    return bands

if __name__=='__main__':
    p=ROOT/sys.argv[1]
    if len(sys.argv)>2:supplement(p,int(sys.argv[2]))
    data=compare(p)
    tl.table(p/'adjacent.csv',data)
    result=contrasts(data)
    tl.table(p/'worst.csv',result)
    for row in result:print(row['shape'], row['selection'], row['pairs'],row['v037_max'],row['candidate_max'])
