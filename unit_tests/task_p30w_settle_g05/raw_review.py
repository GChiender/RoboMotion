"""Simulate the original velocity stress cases separately from the angle API."""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pitch_guard import Guarded
from measure import straight,ROOT,tl,sim
from trials import cases

class PreserveRaw(Guarded):
    projection_kind='block'
    gain=6.
    law='coastpi'

def matrix(g):
    if g=='return':
        return [('step',mu,-1.3,n,g,1,150)for mu in (.9,.7,.5)for g in (2,3,4,1)for n in range(150,174)]
    if g=='reverse':
        return [('step',mu,1.3,n,g,1,150)for mu in (.9,.7,.5)for g in (2,3)for n in range(150,174)]
    if g=='phase':
        return [('step',.9,-1.3,n,g,1,150)for g in range(5,46)for n in range(151,174)]
    if g=='offset':
        return [('step',mu,-1.3,n,g,1,150)for mu in (.9,.7,.5)for g in (2,3)for n in range(150,174)]
    return cases(g)

def inspect(k,cls=PreserveRaw,out=None):
    sh,mu,r,n,g,s,m=k
    rec=sim.Recorder
    class Trace(rec):
        def __init__(self,*args):
            super().__init__(*args)
            Trace.last=self
    try:
        sim.Recorder=Trace
        d=straight(k,cls,out)
        q=Trace.last
        hits=q.finish()['clips']
        jobs=' '.join(a for a,b in zip(q.w.names,hits.sum(axis=0))if b)
        if d['quiet500'] and not (d['pre']or d['wheel']or d['clips']or d['ref_change']):state='ok'
        else:state='limit_or_stop'
        return dict(controller=cls.__name__,status=state,hit=jobs,**d)
    except (ValueError,AssertionError,KeyError)as e:
        return dict(controller=cls.__name__,status=repr(e),hit='',shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
    finally:
        sim.Recorder=rec
        Trace.last=None

def call(k):return inspect(k)

def compare(dest,groups,workers,fn=call):
    dest.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(workers)as p:
        for g in groups:
            rr=list(p.map(fn,matrix(g)))
            tl.table(dest/(g+'.csv'),sorted(rr,key=lambda r:r['status']!='ok'))
            good=[r for r in rr if r['status']=='ok']
            print(g,len(rr),len(good),set(r['status'] for r in rr),set(r['hit']for r in rr),
                  *[round(max(abs(r[k])for r in good),4)for k in ('cycle_rl_n','cycle_rl_20n','cycle_all_n','cycle_wz','error','peak_xy')],flush=True)
if __name__=='__main__':
    compare(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]))
