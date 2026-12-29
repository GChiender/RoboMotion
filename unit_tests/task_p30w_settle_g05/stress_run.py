from raw_review import ROOT,inspect,compare,tl
from measure import rows
from stress_spin import Stress
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
def one(k):return inspect(k,Stress)
def compare_one(args):
    name,k=args
    cycles,guard,side=name.split('_')
    Stress.delay_cycles=float(cycles)
    Stress.guard=guard
    Stress.right_only=side=='right'
    return dict(name=name,**one(k))
def check(out):
    keys=[]
    for file in ('return','reverse'):
        for r in rows(ROOT/'support_case'/(file+'.csv')):
            if r['status']!='ok':keys.append(('step',float(r['mu']),float(r['r']),int(r['n']),int(r['pause']),1,150))
    keys+=list(product(['step'],[.9,.7,.5],[-1.3,1.3],[150],[2,3],[1],[150]))
    modes=('0_none_right','1_left_both','2_left_both','1_all_both','1_tail_both','0_left_both')
    with ProcessPoolExecutor(6)as p:
        data=list(p.map(compare_one,product(modes,keys)))
    tl.table(out,sorted(data,key=lambda r:r['status']!='ok'))
    for n in modes:
        good=[r for r in data if r['name']==n and r['status']=='ok']
        bad=[r for r in data if r['name']==n and r['status']!='ok']
        print(n,len(good),[(r['n'],r['pause'],r['status'],r['hit'])for r in bad],*[round(max(abs(r[k])for r in good),3)for k in ('error','cycle_rl_n','peak_xy')])
if __name__=='__main__':
    if len(sys.argv)==2:check(ROOT/sys.argv[1])
    else:compare(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]),one)
