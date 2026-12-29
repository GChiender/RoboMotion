"""Supplement the original plateau/phase scan with FIR across the same 47 gaps."""
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from measure import ROOT,tl
from check_grid import batch
from settle import Transfer

def matrix():
    r=(-1.3,-.36,-.18,.18,.36,1.3)
    long=(*range(63,108),125,150)
    for a in r:
        yield ('smooth',.7,a,250),list(product(long,(-1,1),(150,250)))
    for a,n in product(r,range(150,174)):
        yield ('smooth',.7,a,n),list(product((74,75),(-1,1),(150,)))

def simulate(dest,workers):
    jobs=[(key,rr[k:k+16],Transfer,'transfer')for key,rr in matrix()for k in range(0,len(rr),16)]
    with ProcessPoolExecutor(workers) as pool:
        rows=[]
        for i,s in enumerate(pool.map(batch,jobs)):
            rows.extend(s)
            if i%30==0:print(len(rows),flush=True)
    tl.table(dest/'extended.csv',rows)
    print('extra',len(rows),sum(r['outcome']!='complete' or not r['stopped'] or bool(r['clips'] or r['pre'] or r['wheel_limit'])for r in rows),flush=True)
if __name__=='__main__':
    simulate(ROOT/sys.argv[1],int(sys.argv[2]))
