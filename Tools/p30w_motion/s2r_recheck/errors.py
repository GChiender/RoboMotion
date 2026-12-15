"""Raw IMU residual diagnostics. All model choices precede this evaluation."""
import json,sys
from pathlib import Path
import numpy as np
from . import support as s
from .support import st,MS,require,sha,write
from .rotate import csv_out

PROFILES={'start':('轮地敏感性','original'),'width':('轮地敏感性','width'),'best':('前髋分离','best')}


def window(clock,anchor,stop):
    return (clock>=anchor)&(clock<=stop)


def yaw(q):
    n=np.linalg.norm(q,axis=1)
    require(q.shape==(len(n),4) and np.all(abs(n-1)<.05),'quaternion')
    x,y,z,w=(q/n[:,None]).T
    a=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    return np.rad2deg(a-a[0])


def signal(t,x):
    require(len(x)==len(t)>2 and np.diff(t).min()>0 and np.diff(t).max()<=10*MS,'time')
    rate=200
    grid=np.arange(t[0],t[-1]+1,5*MS)
    X=np.interp(grid-t[0],t-t[0],x)
    win=np.hanning(len(X))
    y=abs(np.fft.rfft((X-np.average(X,weights=win))*win))
    k=1+y[1:].argmax()
    e=x*x
    parts=np.bincount(t//(1000*MS),weights=e)
    return dict(peak_hz=float(k*rate/len(X)) if y[k]>1e-8 else None,resolution_hz=rate/len(X),
            second=int(parts.argmax()),fraction=float(parts.max()/parts.sum()) if parts.sum()>0 else None,
            rmse=float(np.sqrt(e.mean())),maximum=float(abs(x).max()),time_ms=float(t[abs(x).argmax()]/MS))


def compare(src,root,n):
    w,phases,_=st.read_case(src/'跨场原片',n)
    a=phases[-2][1]
    b=phases[-1][1]
    goal=w['raw_imu_send_ns']
    records=[]
    traces={}
    for key,(d,model) in PROFILES.items():
        stem=root/d/(n+'_'+model)
        stored=json.loads(stem.with_suffix('.json').read_text())
        require(sha(stem.with_suffix('.npz'))==stored['trace_sha256'],'hash')
        with np.load(stem.with_suffix('.npz')) as z:
            start,stop=z['t_ns'][[0,-1]]
            clock=z['t_ns']-a
            mask=window(goal,a,stop)
            t=goal[mask]-a
            qv=w['raw_imu'][mask]
            u=w['send_ns']
            ix=window(u,a,stop)
            jtime=u[ix]-a
            if not traces:
                traces=dict(t_ns=t,gyro=qv[:,3:6],yaw=yaw(qv[:,6:10]),state_ns=jtime,q=w['q'][ix],
                            names=w['joint_names'],release_ns=b-a)
            else:
                np.testing.assert_array_equal(traces['t_ns'],t)
                np.testing.assert_array_equal(traces['state_ns'],jtime)
            est=np.interp(t,clock,yaw(z['quat_xyzw']))
            traces[key+'_yaw']=est-est[0]
            traces[key+'_gyro']=np.stack([np.interp(t,clock,x) for x in z['gyro'].T],1)
            traces[key+'_q']=np.stack([np.interp(jtime,clock,x) for x in z['q'].T],1)
            for seg in ('sit','release'):
                row=stored['scores'][seg]
                seg_mask=(t>=row['start_ns']-a)&(t<row['stop_ns']-a)
                delta=(traces[key+'_gyro']-traces['gyro'])[seg_mask]
                np.testing.assert_allclose(np.mean(delta**2,axis=0)**.5,row['gyro_rad_s'],atol=1e-10)
                ym=(traces[key+'_yaw']-traces['yaw'])[seg_mask]
                require(abs(np.sqrt(np.mean(ym**2))-row['yaw_rmse_deg'])<.0001,'heading')
                for j in range(3):
                    stats=signal(t[seg_mask]-(row['start_ns']-a),delta[:,j])
                    if seg=='release':
                        for k in ('peak_hz','resolution_hz','fraction','second'):stats[k]=None
                    records.append(dict(segment=n,model=key,phase=seg,axis='xyz'[j],
                                        yaw_rmse_deg=row['yaw_rmse_deg'],**stats))
    return traces,records


def run(src,root,out):
    if out.exists():require(not any(out.iterdir()),"existing results")
    else:out.mkdir()
    records=[]
    for n in st.CASE:
        traces,rows=compare(src,root,n)
        with (out/(n+'.npz')).open('xb') as f:np.savez_compressed(f,**traces)
        records.extend(rows)
    csv_out(out/'角速度与偏航.csv',records)
    write(out/'plan.json',dict(script=sha(Path(__file__)),models=PROFILES,source=sha(src/'SHA256SUMS'),
            sign='sim minus observed',units='rad/s,deg',spectral='200Hz, Hann, sit only'))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
