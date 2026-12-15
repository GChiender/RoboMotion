"""Compare body-frame angular velocities on the frozen optical intervals. No time fitting."""
from pathlib import Path
import csv,hashlib
import numpy as np


MS=1_000_000
UNIT=Path(__file__).resolve().parents[3]/'unit_tests'
OPTIC=UNIT/'task_p30w_s2r_jointpatrol/optic/正式/配对.csv'
MOTION=UNIT/'task_p30w_s2r_driveclock/main/整段/整段.csv'
PINS={OPTIC:'8b47e734d681557619fac03db928a5de3f07c620ff16707ee0c0c549877a77c6',
      MOTION:'29ba2a6ed91de48c591cca3594e7158a55ddc6ac6f250a643a9a8f5339344a41'}
EVENTS={'原地左旋_001':'C5','原地右旋_001':'C6','D7':'D1','D8':'D1','D9':'D2','D10':'D2'}
CAMS={'video0':'rear','video2':'front'}
REFERENCE=11
SHIFTS=range(-20,41)

def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PINS[path]:raise ValueError('unexpected source')
    with path.open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))

def angle(t_ns,gyro,start,end):
    """N timestamps, Nx3 rad/s, M pairs of int64 ns. Outputs Mx3 radians."""
    if any(z.dtype!=np.int64 or z.ndim!=1 for z in (t_ns,start,end)) or len(start)!=len(end) or len(t_ns)<3:
        raise ValueError('nanosecond clock')
    dt=np.diff(t_ns)
    if (dt.min()<=0 or dt.max()>6*MS or np.any(start>=end) or np.any(start<t_ns[0]) or np.any(end>t_ns[-1])
        or gyro.shape!=(len(t_ns),3) or not np.isfinite(gyro).all()):raise ValueError('coverage')
    cumulative=np.vstack((np.zeros((1,3)),np.cumsum((gyro[:-1]+gyro[1:])*.5*dt[:,None]*1.e-9,axis=0)))
    def at(q):
        i=np.minimum(t_ns.searchsorted(q,'right')-1,len(dt)-1)
        part=(q-t_ns[i])[:,None]
        interp=gyro[i]+(gyro[i+1]-gyro[i])*part/dt[i,None]
        return cumulative[i]+(gyro[i]+interp)*.5*part*1e-9
    return at(end)-at(start)

def partition(t,on,off):
    if not on<=t<off+200*MS:return None
    if t<on+600*MS:return 'start'
    if t>=off-400*MS:return 'stop'
    return 'cruise'

def summarize(clip,cam,truth,estimate):
    if truth.shape!=estimate.shape or truth.ndim!=2 or truth.shape[1]!=3 or not len(truth) or not np.isfinite([truth,estimate]).all():
        raise ValueError('unpaired rates')
    d=estimate-truth
    rms=lambda x:float(np.sqrt((x*x).mean()))
    return dict(clip=clip,camera=cam,n=len(truth),z_rmse=rms(d[:,2]),xy_rmse=rms(d[:,:2]),xyz_rmse=rms(d),z_bias=float(d[:,2].mean()))

def series(clip):
    if clip not in EVENTS:raise ValueError('unknown clip')
    trial,=(r for r in read(MOTION) if r['clip']==clip and r['lag']=='0')
    on,off=int(trial['on_ns']),int(trial['off_ns'])
    pairs=[r for r in read(OPTIC) if r['event']==EVENTS[clip]]
    result=[]
    for cam,name in CAMS.items():
        other='rear' if name=='front' else 'front'
        seq={}
        for r in pairs:
            s=int(r['end_seq'])
            if s in seq:raise ValueError('duplicate pair')
            seq[s]=r
        for s,r in sorted(seq.items()):
            if r['status']!='ok':continue
            a,b=(int(r[name+'_'+k]) for k in ('begin','end'))
            c,d=(int(r[other+'_'+k]) for k in ('begin','end'))
            mid=(a+b)//2+REFERENCE*MS
            phase=partition(mid,on,off)
            if not phase:continue
            if not 90*MS<b-a<110*MS or max(abs(a-c),abs(b-d))>15*MS:raise ValueError('unexpected camera clock')
            duration=(b-a)*1.e-9
            vec=lambda prefix:np.radians([float(r[prefix+'_'+axis]) for axis in 'xyz'])/duration
            result.append(dict(clip=clip,camera=cam,phase=phase,seq=s,begin=a,end=b,peer_begin=c,peer_end=d,
                board_wait_ms=float(r[name+'_delay']),wait_prev_ms=float(seq[s-1][name+'_delay']) if s-1 in seq and seq[s-1][name+'_delay'] else None,
                rate=vec(name),prior_gyro=vec(name+'_gyro')))
    if len(result)==0:raise ValueError('no data')
    return result

def intervals(clip,rows,t_ns,gyro):
    if (t_ns.ndim!=1 or t_ns.dtype!=np.int64 or len(t_ns)<3 or np.any(np.diff(t_ns)<=0) or gyro.shape!=(len(t_ns),3)
        or clip not in EVENTS or not rows or any(r["clip"]!=clip for r in rows)):raise ValueError("mismatched prediction")
    a=np.array([r['begin'] for r in rows],dtype='int64')
    b=np.array([r['end'] for r in rows],dtype='int64')
    lo=max(t_ns.searchsorted(a.min()-20*MS)-1,0)
    hi=t_ns.searchsorted(b.max()+120*MS)+1
    return a,b,t_ns[lo:hi],gyro[lo:hi]

def detail(clip,t_ns,gyro):
    """Per-frame rate, prediction and metadata. gyro must be body XYZ in rad/s."""
    rows=series(clip)
    a,b,t,w=intervals(clip,rows,t_ns,gyro)
    values=angle(t,w,a+REFERENCE*MS,b+REFERENCE*MS)*1e9/(b-a)[:,None]
    return [dict(r,estimate=v) for r,v in zip(rows,values,strict=True)]

def evaluate(clip,t_ns,gyro):
    """One row per camera, arithmetic RMSE in rad/s for each group of axes."""
    data=detail(clip,t_ns,gyro)
    result=[]
    for cam in CAMS:
        group=[r for r in data if r['camera']==cam]
        result.append(summarize(clip,cam,np.array([r['rate'] for r in group]),np.array([r['estimate'] for r in group])))
    return result
