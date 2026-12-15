"""Calibration sanity check with known synthetic quantisation. No live feedback."""
import sys
from pathlib import Path
import numpy as np
from .wheel import TAPS,SCALE,OFFSETS,curve
from .wheel_run import read,csv_out,require,sha

def synthetic(v,lag):
    # Each window is independent. Discard a guard on every reset boundary.
    u=v.shape[0]
    q=np.cumsum((v[:,1:]+v[:,:-1])*.00025,axis=1)
    q=np.concatenate([np.zeros_like(q[:,:1]),q],axis=1)
    stamps=np.arange(0,400,4)
    q=np.rint(q[:,stamps]/SCALE)*SCALE
    q[:,:6]=np.nan
    q[:,-3:]=np.nan
    sec=np.arange(u*len(stamps))*.002
    for name in TAPS:
        a=0
        if name in ('phase','raw'):
            half=lag if name=='phase' else 0
            x=v[:,np.maximum(stamps-half,0)]
            expected=.5*half
        else:
            width=2*lag if name=='avg' else 16
            nodes=stamps[:,None]-np.arange(width+1)
            w=np.ones(width+1)
            w[[0,-1]]=.5
            x=(v[:,np.maximum(nodes,0)]*w[None,None,:,None]).sum(2)/w.sum()
            expected=.25*width
        x=np.rint(x*65536/130)*130/65536
        mask,loss=curve(sec,q.reshape(-1,4),x.reshape(-1,4),10)
        yield name,expected,mask.sum(0),loss

def run(out):
    rows=[]
    for stage in ('开发','复验'):
        for r in read(out/stage/'轨迹.csv'):
            path=out/stage/r['file']
            require(sha(path)==r['sha256'],'trace')
            with np.load(path)as z:
                v=z['velocity'][:,2,0]
                lag=int(z['lag_ticks'])
                axes=z['axes'][-4:]
            for mode,expect,count,err in synthetic(v,lag):
                for j,axis in enumerate(axes):
                    i=err[:,j].argmin()
                    rows.append(dict(segment=r['segment'],axis=axis,filter=mode,expected=expect,
                        inferred=OFFSETS[i],bias=OFFSETS[i]-expect,n=count[j],raw=err[24,j],best=err[i,j]))
    csv_out(out/'已知相位.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))
