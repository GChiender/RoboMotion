"""Check that exploratory extension did not change the original 14 development profiles."""
import csv,sys
from pathlib import Path
import numpy as np

p,q=[Path(x)/'开发' for x in sys.argv[1:]]
for f in sorted(p.glob('*.npz')):
    with np.load(f) as x,np.load(q/f.name) as y:
        for k in x:
            if k=='diagnostic':v=y[k][:,:5]
            elif k=='modes':v=y[k][:14]
            elif k in ('sim','mit','initial','load0'):v=y[k][:,:14]
            else:v=y[k]
            np.testing.assert_array_equal(x[k],v)
    print(f.name,'equal')
def table(f):
    with (f/'搜索.csv').open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
a,b=table(p),table(q)
assert len(a)==84 and len(b)==150
assert b[:84]==a
print('84/84 original rows identical')
