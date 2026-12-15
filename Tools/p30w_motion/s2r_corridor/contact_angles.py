"""Separate fractional roll and pitch without modifying the frozen baseline."""
from pathlib import Path
import itertools,sys
from unittest.mock import patch
import numpy as np
from . import contact_run as c

FRACTIONS=(0,.5,1)
GRID={f'r{int(2*r)}p{int(2*p)}':(r,p) for r,p in itertools.product(FRACTIONS,repeat=2)}
original=c.predict

def rotate(R,r,p):
    a=r*np.arctan2(-R[1,2],R[1,1])
    b=p*np.arctan2(-R[2,0],R[0,0])
    x,y=np.cos([a,b])
    u,v=np.sin([a,b])
    if r==p==1:
        np.testing.assert_allclose([[y,v*u,v*x],[0.,x,-u],[-v,y*u,y*x]],R,atol=1e-12)
        return R
    return np.array([[y,v*u,v*x],[0.,x,-u],[-v,y*u,y*x]])

def predict(reset,req,board,obs,clock,i,name,R):
    rot=rotate(R,*GRID[name])
    return original(reset,req,board,obs,clock,i,'fit1' if name=='r0p0' else 'mount',rot)

def run(inputs,old,out,stage):
    require=c.require
    train=stage=='train'
    require(stage in ('train','review'),'stage')
    files=[Path(__file__),c.WORK/'angles.md',Path(c.__file__),Path(c.__file__).with_name('contact.py')]
    conditions=dict(code={str(p.relative_to(c.ROOT)):c.sha(p)for p in files},grid={n:list(u)for n,u in GRID.items()},
                    earlier=c.sha(out/'冻结.json'),inputs=c.sha(inputs[0]/'inputs.json'),numpy=np.__version__,mujoco=c.mj.__version__)
    R=c.body.load(inputs[0],'D1L')['R']
    dest=out/'角度拆分'
    if train:
        dest.mkdir()
        c.write(dest/'设计.json',conditions)
    else:
        lock=c.load(dest/'冻结.json')
        require(c.load(dest/'设计.json')==conditions and lock['design']==c.sha(dest/'设计.json')
                and lock['score']==c.sha(dest/'开发/指标.csv') and lock['index']==c.sha(dest/'开发/轨迹.csv'),'lock')
    name='开发' if train else '复验'
    folder=dest/name
    folder.mkdir()
    jobs=[(inputs,old/name,folder,n,j,R)for n in (c.TRAIN if train else c.TEST)for j in range(1+int(n.startswith('D')))]
    with patch.object(c,'predict',predict),patch.object(c,'NAMES',list(GRID)):
        with c.ProcessPoolExecutor(max_workers=4)as pool:idx=list(pool.map(c.trial,jobs))
        require(sum(r['n'] for r in idx)==(169 if train else 161),'count')
        c.csv_out(folder/'轨迹.csv',idx)
        data=c.select(folder)
        if train:
            a,b,cost,ok=c.choose(data)
            frozen=dict(index=c.sha(folder/'轨迹.csv'),design=c.sha(dest/'设计.json'),guarded=c.NAMES[a],free=c.NAMES[b],
                        score=c.sha(folder/'指标.csv'),cost=dict(zip(c.NAMES,cost.tolist())),allowed=dict(zip(c.NAMES,ok.tolist())))
            c.write(dest/'冻结.json',frozen)
            print(frozen)

if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,files)),Path(old),Path(out),stage)
