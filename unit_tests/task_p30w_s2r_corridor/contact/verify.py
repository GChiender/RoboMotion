"""Remove all packets from t onwards. Reverse prediction order and check all outputs."""
import sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from s2r_corridor import contact_angles as a, contact_run as c

def task(job):
    inputs,folder,tag=job
    with np.load(folder/(tag+'.npz'))as f:z=dict(f)
    with np.load(folder.parent/'角度拆分'/folder.name/(tag+'.npz'))as f:w=dict(f)
    for k in ('sim','mit','normal','aux','frame'):
        np.testing.assert_array_equal(z[k][:,0],w[k][:,0])
        np.testing.assert_array_equal(z[k][:,5],w[k][:,-1])
    raw,b=c.s.state.source(inputs,tag[:2] if tag.startswith('D')else tag)
    order=[list(raw['joint_names']).index(k)for k in z['axes']]
    count=0
    for pred,trace in [(a.original,z),(a.predict,w)]:
        resets=[c.s.Reset()for _ in trace['models']]
        with patch.object(c,'predict',pred),patch.object(c,'NAMES',list(trace['models'])):
            for i in reversed(range(len(trace['start']))):
                at=int(trace['start'][i])
                d={}
                for k in ['state','imu','target','cmd']:
                    t=k+'_board_ns'
                    use=raw[t]<at
                    d[t]=raw[t][use].copy()
                    d[k]=raw[k][use].copy()
                out=c.closed(d,at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets,trace['R'])
                for key in ('aux','frame'):
                    y=out.pop(key)
                    if key=='aux':np.testing.assert_array_equal(y[:,:40,:,0].mean(1),trace['normal'][i])
                    if trace['step'][i]>=0:np.testing.assert_array_equal(y[:,trace['step'][i]],trace[key][i])
                for k,x in out.items():np.testing.assert_array_equal(x,trace[k][i])
                count+=len(resets)
    print(folder,tag,count,flush=True)
    return count
if __name__=='__main__':
    *inputs,out=map(Path,sys.argv[1:])
    jobs=[(tuple(inputs),out/stage,r['segment'])for stage in ('开发','复验')for r in c.read(out/stage/'轨迹.csv')]
    with ProcessPoolExecutor(max_workers=4)as pool:n=sum(pool.map(task,jobs))
    assert n==5610
    print(n)
