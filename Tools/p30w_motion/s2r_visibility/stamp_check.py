"""Independently integrate gyro by SciPy and count timing failures from the raw numeric matrix."""
from pathlib import Path
import sys, json, hashlib
from scipy.interpolate import make_interp_spline
from .stamp_score import records
from .stamp import require, MS
import numpy as np

def check_tables(src):
    frames=records(src,'原帧')
    require(len(frames)==len({r['sha256'] for r in frames})==1433,'raw')
    imu=records(src,'惯导')
    rows=records(src,'积分')
    table=records(src,'对照')
    require(len(rows)==1413 and all(int(a['ok']) for a in rows),'intervals')
    rmse=lambda v:float(np.sqrt(np.mean(v*v)))
    worst=0.
    for part in records(src,'片段'):
        key=part['event']
        samples=[r for r in imu if r['event']==key]
        t=np.array([int(g['board_ns'])for g in samples])
        w=np.array([float(g['wz'])for g in samples])
        integral=make_interp_spline((t-t[0])*1e-9,np.degrees(w),k=1).antiderivative()
        for cam in ['video0','video2']:
            fs=[f for f in frames if f['event']==key and f['camera']==cam]
            flow=[f for f in rows if f['event']==key and f['camera']==cam]
            base=np.array([int(g['board_ns'])for g in fs])
            x=np.array([float(g['visual_deg']) for g in fs[1:]])
            delay=np.array([int(g['dequeue_ns'])for g in fs])
            require(len(flow)==len(x),'missing flow')
            for col,d in [('zero',0),('locked',11*MS),('late70',70*MS),('dequeue',delay)]:
                t1=(base+d-t[0])*1e-9
                predicted=np.diff(integral(t1))
                stored=np.array([float(r['gyro_'+col+'_deg']) for r in flow])
                worst=max(worst,float(abs(predicted-stored).max()))
                ref,=[r for r in table if r['event']==key and r['camera']==cam and r['rescale']=='0']
                require(abs(rmse(predicted-x)-float(ref[col]))<1e-9,'score')
    require(worst<1e-9,'integration')
    for sess in ['C','D']:
        rec=[r for r in records(src,'成对') if r['session']==sess]
        require(len(rec)==(6400 if sess=='C' else 5301),'clock')
        require(min(int(r['slower_dequeue_ns']) for r in rec)>100*MS,'slower clock')
    print('independent integral',worst,'degree')
    return worst

def count(src):
    phases=records(src,'拍间余量')
    checks=0
    with np.load(src/'双路时标.npz',allow_pickle=False) as state:
        for rec in records(src,'全程'):
            name=rec['session']+rec['epoch']
            p={int(k[0]):k for k in state[name+'rear'].T}
            q={int(k[0]):k for k in state[name+'front'].T}
            allowed=set(k for k in p.keys()&q.keys()
                        if abs(int(p[k][3])-int(q[k][3]))+int(p[k][4])+int(q[k][4])<=10*MS
                        and max(p[k][4],q[k][4])<=MS)
            require(len(p.keys()&q.keys())==int(rec['present']) and len(allowed)==int(rec['valid']),'pairs')
            old=[k for k in sorted(allowed) if k+1 in allowed]
            due=np.array([min(p[k][1],q[k][1])+250*MS for k in old])
            ready=np.array([max(p[k+1][2],q[k+1][2]) for k in old])
            for row in phases:
                if row['session']+row['epoch']!=name:continue
                checks+=1
                cost=int(row['cost_ms'])*MS
                origin=ready[0]+int(row['phase_ms'])*MS
                latest=(due-origin)//(20*MS)*(20*MS)+origin
                require(int(np.sum(ready+cost>latest))==int(row['phase_miss']),'phase')
                require(int(np.sum(ready+cost+20*MS<=due))==int(row['full_margin']),'deadline')
    require(checks==240,'phases')
    print('independent phase rows',checks)
    return checks

if __name__=='__main__':
    src=Path(sys.argv[1])
    result=dict(independent_max_degree=check_tables(src),phases=count(src),offline=True)
    with (src/'复核.json').open('x') as f:json.dump(result,f,indent=2)
