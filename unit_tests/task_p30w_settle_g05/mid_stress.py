"""Finite displacement probes, frozen directions. No weights, policy samples or updates."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from measure import ROOT,rows,tl
from preflight import frozen,patterns,check_coupled
from pathlib import Path
import sys,json

def run(job):
    multiple,i,c,mu,ref=job
    protocol=json.loads((ROOT.parent/'task_p30w_pre_g05/design.json').read_text())['proposed']
    original=patterns.SCALE
    try:
        patterns.SCALE=multiple*protocol['sigma']
        return [dict(multiplier=multiple,**r)for r in check_coupled((i,c,mu,ref))]
    finally:patterns.SCALE=original

if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    src=rows(dest/'mid.csv')
    base=[(*k,float(r['final_deg']))for k,r in zip(frozen(),src,strict=True)if k[2]==.7]
    keys=[(s,*k)for s in (2,3) for k in base]
    with ProcessPoolExecutor(int(sys.argv[2]))as pool:
        data=[]
        for i,res in enumerate(pool.map(run,keys),1):
            data.extend(res)
            if i%50==0: print(i,flush=True)
    tl.table(dest/'sensitivity.csv',data)
    for s in (2,3):
        rr=[r for r in data if r['multiplier']==s]
        print(s,len(rr),len({r['case'] for r in rr if r['crossed']}),sum(r[k+'_'+t] for r in rr for k in ('plus','minus') for t in ('clips','failed','limits')))
