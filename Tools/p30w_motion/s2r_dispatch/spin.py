"""A paired sensitivity run on the previously observed P38 boundary only."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import sys,math
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .mission import offline,simulate,sim,MODES,DYNAMICS,MAPS
from .audit import trial,load,require,csv_out,sha
from .collate import read,write


def good(a):
    return len(a)==26 and all(len(v)==3 and math.hypot(*v)<=.05 for v in a)


def once(job):
    out,layout,model,mode=job
    history=deque(maxlen=26)
    samples=[]
    class Instrument(sim.Sensors):
        def update(self,t,w,m,*args):
            row=tuple(float(x) for x in w.aged[0])
            history.append(row)
            samples.append((t,t-5,*row))
            return super().update(t,w,m,*args)

    class Gate(sim.Safety):
        def observe(self,*args):
            super().observe(*args)
            if not good(history):
                self.stop=False
                self.since=self.good_since=None
                self.clearance=False
    with patch.object(sim,'Sensors',Instrument),patch.object(sim,'Safety',Gate):
        r=simulate((out,'P38',layout,model,mode,'normal'))
    folder=out/r['folder']
    with (folder/'imu.npz').open('xb') as f:np.savez_compressed(f,gyro=samples)
    return r


def run(root,out):
    offline()
    require(sha(root/'地图.json')==MAPS,'maps')
    layout=load(root/'地图.json')['P38']
    old=read(root/'normal-a/回执.csv')
    jobs=[(out,layout,m,v) for m in DYNAMICS for v in MODES]
    out.mkdir()
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(once,jobs))
    write(out/'results.json',results)
    pairs=[]
    for r in results:
        folder=out/r['folder']
        summary,acks,rest,lights=trial((folder,layout,r))
        require(summary['pass_checks'] and len(acks)==24,'route')
        ref=[a for a in old if a['site']=='P38' and a['model']==r['model'] and a['mode']==r['mode']]
        with np.load(folder/'imu.npz') as f:imu=f['gyro']
        for v,w in zip(ref,acks,strict=True):
            require(v['action']==w['action'],'binding')
            sub=imu[(imu[:,0]>=w['ms']-500)&(imu[:,0]<=w['ms'])]
            require(good(sub[:,2:]) and (sub[:,1]==sub[:,0]-5).all(),'observed timing')
            pairs.append(dict(**w,prior_time=v['ms'],prior_xyz=v['spin_xyz'],delta=w['ms']-int(v['ms']),
                   estimated_peak=np.linalg.norm(sub[:,2:],axis=1).max(),xyz_ok=int(w['spin_xyz']<=.05)))
    csv_out(out/'三轴.csv',pairs)
    print(len(pairs),sum(x['xyz_ok'] for x in pairs),max(x['spin_xyz'] for x in pairs))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
