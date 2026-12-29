"""Compare the already declared references once the rate input has reached zero."""
import sys
from itertools import product
from left_entry import study,ROOT,one,sets,grid_for
from bilateral import diagnose
from native_return import Native
from measure import rows,tl
from concurrent.futures import ProcessPoolExecutor
from core_v03.controller import TURNS

def past():
    return [('step',float(r['mu']),1.3,int(r['n']),int(r['pause']),1,150)for r in rows(ROOT/'recheck_left/previous.csv') if r['status']!='ok']
def wider():
    return list(product(['step'],[.9],[1.3],[150,153,156,160,161,165,166,167,168,170,172,173],range(12,20),[1],[150]))
def static():
    return [k for k in grid_for('expanded') if k[1]==.9 and k[4]>=13]

if __name__=='__main__':
    dest=ROOT/sys.argv[1];count=int(sys.argv[2]);group=sys.argv[3]
    if group=='trace':
        dest.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(count)as pool:
            rec=list(pool.map(diagnose,[(Native,k,dest)for k in past()]))
        tl.table(dest/'probe.csv',rec)
    else:
        names=sys.argv[4:] or sets('bands')[0]+['transit+clock+prebrake','transit+clock+pitch+roll','transit+clock+pose','transit+clock+velocity']
        study(dest,names,{'wider':wider,'past':past,'static':static}[group](),count,func=one)
