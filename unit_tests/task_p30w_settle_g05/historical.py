"""Replay observed command sequences. No reinitialization at D05, D06 or D07."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from measure import ROOT,tl
from settle import Transfer
import replay_chains as rep

def sustained(job):
    branch,mu,rate,shape=job
    w=rep.warm(mu,[],rep.CLS)
    seq=rep.synthetic(rate,shape)
    cmd=np.zeros((len(seq),3));cmd[:,2]=seq
    status,d=rep.simulate(w,cmd,mu)
    assert status=='complete'
    with np.load(rep.OLD/'carrier'/f'S_{mu}_{rate}_{shape}_carrier.npz') as old:
        np.testing.assert_array_equal(d['cmd'],old['cmd'])
        previous=np.vstack([np.zeros((1,3)),d['accepted'][:-1]])
        np.testing.assert_allclose(d['accepted'],previous+np.clip(cmd-previous,-.1,.1),atol=1e-12,rtol=0.)
        same=sum(np.array_equal(d[k],old[k])for k in old.files)
        count=len(old.files)
    vel,om=map(np.linalg.norm,np.split(w.data.qvel[:6],2))
    c=w.controller
    return dict(branch=branch,mu=mu,rate=rate,shape=shape,outcome=status,equal_fields=same,total=count,
                **rep.metrics(d,0,len(seq)),stop_ok=int(vel<.03 and om<.06),peak_control_wz=abs(d['vel'][:,5]).max(),
                peak_request=c.demand_peak,peak_alloc=c.allocated_peak,projections=c.projections)
def run(out):
    rep.OUT=out
    out.mkdir(parents=True)
    _,rep.CASES=tl.load()
    rep.CLS=Transfer
    with ProcessPoolExecutor(8)as pool:
        rr=[r for g in pool.map(rep.chain,product(['transfer'],rep.MU,['D02','D04']))for r in g]
        tl.table(out/'chains.csv',rr)
        long=list(pool.map(sustained,product(['transfer'],rep.MU,[-1.3,1.3,-.36,.36,-.18,.18],['direct','smooth'])))
        tl.table(out/'stress.csv',long)
        for group in [rr,long]:
            print(len(group),'counts',*[sum(r[k]for r in group)for k in ('pre','clips','touch')],'fail_stop',sum(r['stop_ok']==0 for r in group))
if __name__=='__main__':
    run(ROOT/sys.argv[1])
