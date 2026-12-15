"""Post-hoc vertical displacement sanity check. Never used to select a candidate."""
from pathlib import Path
import sys
import numpy as np
from .initial import MS,MODES
from .initial_run import read,load,sha,write,csv_out,require,short,est


def displacement(stamps,az,at,horizon_ms,v0):
    t=stamps-int(at)
    end=horizon_ms*MS
    if t[0]>0 or t[-1]<end or end<=0 or np.any(np.diff(t)<=0):raise ValueError('support')
    u=np.r_[0,t[(t>0)&(t<end)],end]
    a=np.interp(u,t,az)
    if np.diff(u).max()>10*MS or not np.isfinite(a).all():raise ValueError('gap')
    # The integral of (end-t)*a(t) is exact by Simpson's rule on each linear segment.
    w=(end-u)*1.e-9
    return v0*end*1.e-9+np.sum((w[:-1]*a[:-1]+(w[:-1]+w[1:])*(a[:-1]+a[1:])+w[1:]*a[1:])*
                               np.diff(u)*1.e-9/6)


def run(inputs,root):
    chosen=load(root/'冻结.json')['selected']
    rows=[]
    summary=[]
    for stage in ('开发','复验'):
        for rec in read(root/stage/'轨迹.csv'):
            path=root/stage/rec['file']
            require(sha(path)==rec['sha256'],'modified')
            raw,b=short.state.source(inputs,rec['source'])
            with np.load(path) as f:d=dict(f)
            quiet=np.unique(d['quiet'])
            require(len(quiet)==1 and quiet[0]<min(d['cut']),'anchor')
            t=raw['imu_board_ns']
            az=est.speed.inertial(t,raw['imu'],quiet[0])[0][:,2]
            for mode in ('sr9',chosen):
                k=MODES.index(mode)
                np.testing.assert_array_equal(d['initial'][:,k,2],d['initial'][:,0,2])
                initial=d['load0'][:,k,1:].sum(1)
                for j in (1,2):
                    head=dict(stage=stage,segment=rec['segment'],mode=mode,ms=j*20)
                    simulated=d['sim'][:,k,j,2]-d['sim'][:,k,0,2]
                    measured=np.array([displacement(t,az,at,j*20,v) for at,v in zip(d['cut'],d['initial'][:,k,2])])
                    delta=(simulated-measured)*1000
                    for i,at in enumerate(d['cut']):
                        rows.append(dict(**head,cut_ns=at,imu_mm=measured[i]*1000,sim_mm=simulated[i]*1000,
                                         error_mm=delta[i],force_n=initial[i]))
                    item=dict(**head,n=len(delta),rmse_mm=np.mean(delta**2)**.5,bias_mm=delta.mean(),
                              p95_mm=np.percentile(abs(delta),95),median_load_n=np.median(initial),
                              below_1n=int((initial<1.).sum()))
                    summary.append(item)
                    if stage=='复验':print(*item.values())
    csv_out(root/'垂向复核.csv',summary)
    csv_out(root/'垂向逐窗.csv',rows)
    write(root/'垂向复核.json',dict(code=sha(Path(__file__)),plan=sha(short.e.SCRATCH/'diagnostic.md'),
          preselected=sha(root/'冻结.json'),n=len(rows),post_hoc=True))


if __name__=='__main__':
    *files,out=map(Path,sys.argv[1:])
    run(tuple(files),out)
