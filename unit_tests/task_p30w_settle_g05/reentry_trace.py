"""Identify the first support, body and effort deviations for raw pressure experiments."""
from return_pose import *
from no_reset_trace import group
from concurrent.futures import ProcessPoolExecutor
from measure import tl

def one(job):
    path,variant,n,g=job
    Stance.support=variant
    return dict(variant=variant,**group((path/variant,Stance,n,g)))
if __name__=='__main__':
    focus=((153,17),(153,24),(154,24),(151,27),(161,10),(156,21),(158,25),(166,10),(160,5),(160,12),(150,5),(162,20))
    path=ROOT/sys.argv[1]
    labels=sys.argv[2:]
    for name in labels:(path/name).mkdir(parents=True)
    with ProcessPoolExecutor(3)as pool:
        data=list(pool.map(one,[(path,key,n,g)for key in labels for n,g in focus]))
    tl.table(path/'table.csv',data)
