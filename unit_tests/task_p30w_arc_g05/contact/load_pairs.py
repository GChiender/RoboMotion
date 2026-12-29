"""Aggregate with identical arithmetic for both branches, including unchanged cases."""
from pathlib import Path
import sys
import numpy as np
from fixed_cases import rows


def key(r):
    return r["shape"],float(r["mu"]),int(r["pause"])


def read(file):
    result = {key(row): row for row in rows(root/file)}
    assert len(result)==270
    return result


root = Path(sys.argv[1])
old, new = read("before.csv"), read("sweep.csv")
assert old.keys()==new.keys()
for mu in (.5,.7,.9,None):
    keys=[k for k in sorted(old) if mu is None or mu==k[1]]
    print("mu",mu,len(keys))
    for name in ("early","full","smooth","four","ns","good","clips","pre","touch","xy","drift","error"):
        u,v=[np.array([abs(float(r[k][name])) for k in keys]) for r in (old,new)]
        print("%8s %.3f → %.3f max %.3f → %.3f lower/same/higher %d/%d/%d"%(name,u.mean(),v.mean(),u.max(),v.max(),(v<u).sum(),(v==u).sum(),(v>u).sum()), keys[v.argmax()] if name=="full" else "")
print("paired matrix vs independent replay")
for r in rows(root/"paired/paired.csv"):
    k = (r["shape"],0.9,int(r["pause"]))
    for prefix, table in (("joined_",old),("candidate_",new)):
        for field, selected in (("rl_n","full"),("early_rl_n","early"),("rl_20n","smooth"),("all_n","four")):
            assert float(r[prefix+field])==float(table[k][selected]), (k,prefix,field)
print("17/17 RL peak, window, first 480 ms and all-contact peaks exactly reproduced")
