"""Prefix isolation and counter-order check for all six physical models."""
import sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_precision.attitude_run import c,projected,frozen,NAMES

def task(job):
    inputs,folder,tag,par=job
    with np.load(folder/(tag+'.npz'))as f:z=dict(f)
    raw,b=c.s.state.source(inputs,tag[:2] if tag.startswith('D')else tag)
    order=[list(raw['joint_names']).index(k)for k in z['axes']]
    np.testing.assert_array_equal(z['models'],NAMES)
    resets=[c.s.Reset() for _ in NAMES]
    def predict(*args):return projected(*args,par,tag[0])
    with patch.object(c,'predict',predict),patch.object(c,'NAMES',NAMES):
        for i in reversed(range(len(z['start']))):
            at=int(z['start'][i])
            d={}
            for k in ['state','imu','target','cmd']:
                t=k+'_board_ns'
                use=raw[t]<at
                d[t]=raw[t][use].copy()
                d[k]=raw[k][use].copy()
            out=c.closed(d,at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets,z['R'])
            for key in ('aux','frame'):
                y=out.pop(key)
                if key=='aux':np.testing.assert_array_equal(y[:,:40,:,0].mean(1),z['normal'][i])
                if z['step'][i]>=0:np.testing.assert_array_equal(y[:,z['step'][i]],z[key][i])
            for k,x in out.items():np.testing.assert_array_equal(x,z[k][i])
    count=len(z['start'])*len(resets)
    print(folder.name,tag,count,flush=True)
    return count

if __name__=='__main__':
    *inputs,old,out=map(Path,sys.argv[1:])
    lock=frozen(inputs,old,out)
    jobs=[(tuple(inputs),out/stage,r['segment'],lock['estimate']) for stage in ('开发','复验')for r in c.read(out/stage/'轨迹.csv')]
    with ProcessPoolExecutor(max_workers=4)as pool:n=sum(pool.map(task,jobs))
    c.require(n==1980,'counts')
    print(n,'identical')
