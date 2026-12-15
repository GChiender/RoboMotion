"""Post-hoc negative control: use the timing correction from an earlier frame."""
import csv
import sys
from pathlib import Path
import numpy as np
from .optic_math import corrections
from .optic_source import read, require
from .optic_audit import write


def shifted(h,idx,period,lags):
    out=[]
    for lag in lags:
        if lag<0:
            raise ValueError("future index")
        old=idx-lag
        q=corrections(h[0],h[1],np.maximum(old,0),period,21,h[4])
        q[(old<0) | (h[0,idx]-h[0,np.maximum(old,0)]!=lag)]=np.nan
        out.append(q)
    return np.stack(out)


def run(folder):
    with (folder/"逐帧.csv").open(encoding="utf8") as f:
        published={(r['event'],r['camera'],int(r['seq'])):r for r in csv.DictReader(f)}
    windows,proof=read()
    lags=range(12)
    residuals={}
    for d in windows:
        event=d["event"]
        times=d["t"]
        alt=shifted(d["history"],d["idx"],proof["period_ms"],lags)
        keep=np.all(np.isfinite(alt),axis=0)
        good=keep[1:] & keep[:-1] & np.isfinite(d["z"][:,2])
        t_a=(times[None,:-1]+alt[:,:-1])[:,good]+11
        t_b=(times[None,1:]+alt[:,1:])[:,good]+11
        ref=np.degrees(d["integral"](t_a.ravel(),t_b.ravel()))[:,2].reshape(t_a.shape)
        records=[published[event,d["cam"],int(j)] for j in d["seq"][1:][good]]
        raw=np.array([float(r["raw_z"]) for r in records])
        verify=np.array([float(r["smooth_z"]) for r in records])
        require(np.allclose(verify,ref[0],rtol=0,atol=1e-9),"control reference")
        obs=d["z"][good,2]
        residuals.setdefault("C" if event[0]=="C" else event,[]).append(obs-np.vstack([raw,ref]))
    scores=[]
    for event,groups in residuals.items():
        residual=np.concatenate(groups,axis=1)
        for lag,errors in zip(["raw",*lags],residual):
            scores.append(dict(event=event,lag=lag,n=len(errors),
                               z_rmse=float(np.sqrt(np.mean(errors**2)))))
    write(folder/"错位对照.csv",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]))
