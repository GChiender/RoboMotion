"""Phase check using the verified historical publication labels only for auditing."""
import sys
from pathlib import Path
import numpy as np
from .wheel_run import reference,sha,require,read,csv_out,H

def run(old,out):
    rows=[]
    for stage in ['开发','复验']:
        for r in read(out/stage/'轨迹.csv'):
            path=out/stage/r['file']
            base=reference(old,r['segment'])
            require(sha(path)==r['sha256'] and sha(old/r['file'])==r['previous'],'changed')
            with np.load(path)as z:x=dict(z)
            fire=base['sr9_fire'][:,0]
            require(np.all(fire==fire[0]),'mixed publication')
            target=np.stack([m[q.searchsorted(40)-1] for q,m in zip(x['ticks'],x['mit'])])
            err=np.mean((target[... ,12:,1]-x['target'][:,0,12:,1])**2,axis=1)**.5
            delta=x['sim'][:,:,1,38:42]-x['actual'][:,None,0,12:,1]
            v=np.mean(delta**2,axis=(0,2))**.5
            rows.append(dict(segment=r['segment'],windows=len(delta),first_published=int(fire.sum()),
                target_rmse=np.mean(err**2)**.5,max_window=err.max(),sr9=v[0],rr=v[3],fitRR=v[15],fitClosed=v[18]))
    csv_out(out/'首拍.csv',rows)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
