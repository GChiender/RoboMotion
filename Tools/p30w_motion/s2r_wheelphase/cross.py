"""Post-hoc paired sensitivity to an added 5.5 ms wheel delay, unchanged 12 leg axes."""
from . import longer
from .source import *
import sys
import numpy as np
from unittest.mock import patch
from s2r_hipphase.plant_math import arm_tape
def delayed(name,b,clock,tx,u,st,s):
    require(name=='record','arm')
    result=arm_tape('wheel55',b,clock,tx,u,st,s)
    base=arm_tape(name,b,clock,tx,u,st,s)
    np.testing.assert_array_equal(result[:,:12],base[:,:12])
    np.testing.assert_array_equal(result[11:,12:],base[:-11,12:])
    return result
def run(dest,n):
    with patch.object(longer,'arm_tape',delayed):
        longer.evaluate(dest,n)
    raw=read(HERE/'延伸/摘要.csv');lag=read(dest/'摘要.csv')
    require(len(raw)==len(lag) and all(all(a[k]==b[k] for k in ('clip','seed_ns','history','arm','vx','vy','vz')) for a,b in zip(raw,lag)),'not paired')
    put(dest/'轮时序.json',dict(code=sha(Path(__file__)),ms=5.5,prior=sha(HERE/'延伸/摘要.csv'),changed=sum(a['command']!=b['command'] for a,b in zip(raw,lag))))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
