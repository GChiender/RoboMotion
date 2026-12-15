"""Reverse-order replay from records physically cropped before each cutoff; no future board or evaluation inputs."""
import sys,hashlib,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_dispatch import initial_run as r
from s2r_traction import steer

def task(job):
    files,folder,item=job
    raw,meta,_,proof=steer.read(*files[:-1],item['source'],False)
    assert proof['raw']==item['raw'] and proof['cmd']==item['cmd']
    path=folder/item['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    with np.load(path) as f:z=dict(f)
    back=np.array([list(raw['joint_names']).index(n) for n in z['axis_names']])
    n=len(z['cut'])
    reset=r.short.Reset()
    for j in reversed(range(n)):
        a=int(z['cut'][j])
        d={}
        for k in ('target','state','imu','cmd'):
            t=k+'_board_ns'; mask=raw[t]<a
            d[k],d[t]=raw[k][mask].copy(),raw[t][mask].copy()
        clock=meta['board']
        board=clock[clock<=a].copy()
        assert board[-1]==a
        b=dict(board=board,lag=1450,edges=np.array([[meta['edges'][0,0],0]]))
        y=r.predict_one(d,b,back,len(board)-1,reset)
        for k,v in y.items():np.testing.assert_array_equal(v,z[k][j])
        ts=z['board'][j]
        st=raw['state'][raw['state_board_ns'].searchsorted(ts,'right')-1]
        gyro=raw['imu'][raw['imu_board_ns'].searchsorted(ts,'right')-1,3:6]
        measured=st[:,:,0].copy()
        measured[:,3::4]=st[:,3::4,1]
        np.testing.assert_array_equal(z['actual'][j],measured)
        np.testing.assert_array_equal(z['gyro'][j],gyro)
    print(item['segment'],n,n*25,'OK',flush=True)
    return n

if __name__=='__main__':
    *files,out=map(Path,sys.argv[1:])
    jobs=[]
    for name in ('开发','复验'):
        folder=out/name
        with (folder/'轨迹.csv').open(encoding='utf-8-sig') as stream:
            jobs += [(files,folder,row) for row in csv.DictReader(stream)]
    with ProcessPoolExecutor(max_workers=4) as pool:assert sum(pool.map(task,jobs))==330
    print('all 8250 reproduced and all 330 targets match')
