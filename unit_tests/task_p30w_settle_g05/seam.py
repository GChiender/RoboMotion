"""Fixed-command test, never a deployable high-speed path."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
from measure import straight,ROOT,tl,Contact,Direct
from trials import cases
from settle import Transfer

def run(job):
    cls,key=job
    arg=dict(name=cls.__name__)
    try:
        return dict(**arg,status='ok',**straight(key,cls))
    except (ValueError,AssertionError) as e:
        sh,mu,r,n,g,s,m=key
        return dict(**arg,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)

def keys(g):
    if g=='offset':return [('step',mu,-1.3,n,g,1,150)for mu in (.9,.7,.5)for g in (2,3) for n in range(150,174)]
    return cases(g)

if __name__=='__main__':
    path=ROOT/sys.argv[1]
    labels=[dict(Direct=Direct,Contact=Contact,Transfer=Transfer)[x]for x in sys.argv[3:]]
    with ProcessPoolExecutor(17) as pool:
        rr=list(pool.map(run,product(labels,keys(sys.argv[2]))))
    tl.table(path,sorted(rr,key=lambda x:x['status']!='ok'))
    for cls in labels:
        rs=[r for r in rr if r['name']==cls.__name__]
        good=[r for r in rs if r['status']=='ok']
        print(cls.__name__,len(rs),len(good),'quiet',sum(r['quiet500']for r in good),'unsafe',sum(bool(r['clips'] or r['wheel'] or r['pre'] or r['ref_change'])for r in good),'max',*[round(max(abs(r[k])for r in good),3)for k in ('error','rl_n','rl_20n','all_n','wz','clips','pre','wheel','peak_xy')])
