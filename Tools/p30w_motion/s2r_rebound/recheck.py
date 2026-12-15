"""Re-evaluate all columns from the archived samples and independent integrated rollouts."""
from pathlib import Path
import sys,tempfile,numpy as np
from .checkpoint import HERE,require,sha,read
from . import audit,continuous,measure
def same(left,right):
    files=lambda p:{s.name for s in p.iterdir() if s.is_file()}
    require(files(left)==files(right),'inventory')
    for name in files(left):
        a,b=left/name,right/name
        if name.endswith('.npz'):
            with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
                require(set(x)==set(y) and all(np.array_equal(x[k],y[k]) for k in x),'samples')
        else:require(sha(a)==sha(b),name)
def main(n):
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        measure.run(t/'制动',n)
        audit.run(HERE/'航向',t/'评估',n)
        continuous.run(t/'整段',n)
        for k in ('评估','制动','整段'):same(HERE/k,t/k)
        print('三组表格和实测对齐轨迹复算一致')
if __name__=='__main__':main(int(sys.argv[1]))
