"""Sensitivity by measured support proxy, preserving restarts in the resampling."""
from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
from .torque_run import sha,read,csv_out,NAMES,require
from s2r_dispatch.initial import block_weights

def run(root):
    rows=[]
    for folder in (root/'开发',root/'复验'):
        group=defaultdict(list)
        for r in read(folder/'轨迹.csv'):
            path=folder/r['file']
            require(sha(path)==r['sha256'],'trace')
            with np.load(path)as z:
                support=z['support']
                sq=np.stack([(z[mode][:,:,1,38:42]-z['truth'][:,None,0,12:,1])**2
                         for mode in ('sim','replay')],1)
                group[r['source']].append((support,sq))
        for n,items in group.items():
            label=np.concatenate([s for s,_ in items])
            e=np.concatenate([y for _,y in items])
            w=block_weights([len(s)for s,_ in items])
            for i,mode in enumerate(('sim','replay')):
                denom=e[:,i].sum((0,2))
                for k in (-1,0,1,2):
                    mask=(label==k)
                    count=mask.sum(1)
                    if not count.sum():continue
                    sums=(e[:,i]*mask[:,None]).sum(2)
                    boot_n=w@count
                    a=boot_n>0
                    trials=np.sqrt((w[a]@sums)/boot_n[a,None])
                    level=(sums.sum(0)/count.sum())**.5
                    for j,key in enumerate(NAMES):
                        diff=trials[:,0]-trials[:,j]
                        lo,hi=np.percentile(diff,[2.5,97.5]) if np.sum(count>0)>=10 else [None,None]
                        rows.append(dict(source=n,run=mode,level=k,model=key,wheels=count.sum(),
                            windows=np.sum(count>0),n_boot=len(diff),rmse=level[j],sse_fraction=sums[:,j].sum()/denom[j],
                            gain=level[0]-level[j],lo=lo,hi=hi))
    csv_out(root/'分载区间.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))
