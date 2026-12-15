"""Secondary time course. Use signed intervention contrasts, without new fits."""
import sys
from pathlib import Path
import numpy as np
from collections import defaultdict
from .wheel_score import CLOSED,SPECS,read,csv_out,block_weights,loss,sha,require,H

def run(out):
    rows=[]
    for stage in ['开发','复验']:
        groups=defaultdict(list)
        for r in read(out/stage/'轨迹.csv'):
            path=out/stage/r['file']
            require(sha(path)==r['sha256'],'changed')
            with np.load(path)as z:x=dict(z)
            sq=np.mean(loss(x)[:,:,:,12:16]**2,axis=3)
            cmd=np.concatenate([x['mit'][:,None],x['other_mit']],axis=1)
            target=np.stack([a[:,q.searchsorted(H)-1]for a,q in zip(cmd,x['ticks'])])
            ce=np.mean((target[:,:,:,12:,1]-x['target'][:,None,:,12:,1])**2,axis=3)
            groups[r['source']].append((sq,ce))
        for n,parts in groups.items():
            x,u=[np.concatenate(g) for g in zip(*parts)]
            b=block_weights([len(item[0]) for item in parts])/len(x)
            for k in range(10):
                l=x[:,:,k]
                head=dict(source=n,ms=20*(k+1),windows=len(l))
                for j,c in enumerate(CLOSED):
                    # Phase of inputs before the endpoint. Group comparisons to nominal autonomous.
                    delta=np.sqrt(b@l[:,0])-np.sqrt(b@l[:,c])
                    lo,hi=np.percentile(delta,[2.5,97.5])
                    ref=(j*4)
                    rms=np.mean(l,0)**.5
                    rows.append(dict(**head,model=SPECS[c],target_rmse=u[:,j,k].mean()**.5,
                        wheel=rms[c],fixed_sr9_targets=rms[ref],recorded=rms[ref+3],
                        improvement=rms[0]-rms[c],lo=lo,hi=hi))
    csv_out(out/'误差发展.csv',rows)

if __name__=='__main__':run(Path(sys.argv[1]))
