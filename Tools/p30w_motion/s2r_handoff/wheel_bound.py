"""Post-hoc distance to the convex hull of causal outputs. Not a forecast."""
import numpy as np
from pathlib import Path
import sys
from .wheel_run import read,csv_out,require,sha,MODELS

def lower(v,truth,extra):
    require(v.shape[:1]+v.shape[2:]==truth.shape and np.isfinite(v).all() and np.isfinite(truth).all()
            and np.isfinite(extra) and extra>=0,'shape')
    return np.maximum(0.,abs(truth-np.clip(truth,v.min(1),v.max(1)))-extra)

def run(out):
    rows=[]
    for stage in ['开发','复验']:
        for r in read(out/stage/'轨迹.csv'):
            path=out/stage/r['file']
            require(sha(path)==r['sha256'],'integrity')
            with np.load(path)as z:
                y=z['velocity'][:,:,:,:41]
                truth=z['truth'][:,0,12:,1]
                names=z['axes'][12:]
                same=(np.max(abs(y-y[:,:,:1]),axis=(2,3,4))==0).sum(axis=0)
            for j,m in enumerate(MODELS):
                v=y[:,j,0]
                for width in [0,1,2,4,8,20]:
                    err=lower(v[:,-1-2*width:],truth,130/65536)
                    for k,name in enumerate([*names,'all']):
                        a=err[:,k] if k<4 else err
                        rows.append(dict(segment=r['segment'],model=m,axis=name,support_ms=width,
                           n=a.size,invariant_windows=same[j],windows=len(v),lb_rmse=np.mean(a*a)**.5,
                           over_015=int(np.sum(a>.15))))
    csv_out(out/'首拍下界.csv',rows)

if __name__=='__main__':run(Path(sys.argv[1]))
