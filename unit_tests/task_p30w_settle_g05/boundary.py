"""Replay the historic MID encoding experiment. No hold-out episodes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
from coded_source import verified,contract
from measure import tl,ROOT
from settle import Budget, Direct, Transfer
from arc_contact import Contact
import representation as rep

class Check(Budget,Contact):pass

def single(job):
    kind,i,c,mu=job
    before=rep.design.Controller
    try:
        if kind=="current":
            rep.design.Controller=Transfer
            return with_provenance(i,c,mu)
        rep.design.Controller={"probe":Check,"transfer":Transfer,"direct":Direct}[kind]
        return rep.case((i,c,mu))
    finally:
        rep.design.Controller=before

def with_provenance(i,c,mu):
    """Compare 6 fresh rollouts from the validated source, not a cached nominal score."""
    if i<0 or i>=len(contract.PLAN) or contract.PLAN[i]!=c:raise ValueError("unexpected profile")
    nominal,e,_=rep.plan(c)
    raw=contract.source(c)
    output=[]
    for mode in rep.MODES:
        copy=rep.encode(nominal,mode,e)
        v=verified(c,raw,copy)
        row,obs,mit=rep.coast(rep.prime(v,e,mu),v,e)
        if mode=="nominal":
            base,old,orig=row,obs,mit
        np.testing.assert_array_equal(old,obs)
        np.testing.assert_array_equal(orig,mit)
        d=abs(mit-orig)
        output.append(dict(case=i,**c,mu=mu,encoding=mode,**row,
            same_float_commands=int(np.array_equal(nominal.astype("f"),copy.astype("f"))),
            common_last_observation=int(np.array_equal(obs[0],old[0])),
            common_first_observation=int(np.array_equal(obs[1],old[1])),
            first_max_leg_rad=d[1,:12].max(),first_max_wheel_rad_s=d[1,12:].max(),
            max_leg_rad=d[1:,:12].max(),max_wheel_rad_s=d[1:,12:].max(),
            delta_deg=row["final_deg"]-base["final_deg"]))
    return output

def run(name,path,limit=None):
    plan=list(rep.design.design())
    jobs=[(name,i,c,mu) for i,c in enumerate(plan)for mu in rep.design.SURFACES]
    with ProcessPoolExecutor(max_workers=12) as pool:
        cases=[r for group in pool.map(single,jobs[:limit])for r in group]
    tl.table(path,cases)
    for k in rep.MODES:
        rs=[v for v in cases if v['encoding']==k]
        good=[v for v in rs if v['outcome']=='complete']
        print(k,len(rs),len(good),'stop fail/clip/limit',*[sum(r[f] for r in good)for f in ('stop','clips','limits')], 'error/maxleg/wheel',*[max(abs(r[f])for r in good)for f in ('delta_deg','max_leg_rad','max_wheel_rad_s')])
if __name__=='__main__':
    run(sys.argv[1],ROOT/sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
