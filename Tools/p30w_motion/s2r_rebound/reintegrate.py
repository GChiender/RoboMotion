"""Recreate each simulator warm start and fork under a throwaway root."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from . import branch,checkpoint
from .checkpoint import HERE,OLD,require,sha,put,key,sys
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
def compare_npz(left,right):
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        require(set(a)==set(b) and all(np.array_equal(a[k],b[k]) for k in a),'array mismatch '+str(right))
def run_one(job):
    name=key(job[0])
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'初态').mkdir()
        work=root/'对照'
        work.mkdir()
        with patch.object(checkpoint,'HERE',root),patch.object(branch,'HERE',root):
            rec=checkpoint.capture(job)
            put(root/'起点.json',{name:rec})
            compare_npz(root/'初态'/(name+'.npz'),HERE/'初态'/(name+'.npz'))
            source=checkpoint.parent(job)
            for arm in branch.ARMS:
                branch.simulate(job,arm,source,work)
                compare_npz(work/(arm+'.npz'),HERE/'对照'/name/(arm+'.npz'))
            return name,rec['steps']
if __name__=='__main__':
    require(json.loads((HERE/'试验.json').read_text())==branch.signature(),'version')
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        rows=list(pool.map(run_one,checkpoint.jobs()))
    print('完整重跑一致',len(rows),sum(q for s,q in rows),len(branch.ARMS)*len(rows))
