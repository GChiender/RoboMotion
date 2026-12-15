"""P30W offline telemetry check. Accept a native archive, report to stdout, never fill gaps."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

def forecast(events,n):
    for k in range(4,len(events)):
        if all(events[k-i]==events[k]-i*256 for i in range(1,5)):
            return int(events[k]),list(range(int(events[k])+256,n-3,256))
    return None,[]

def check(t,names,q,v,tau,interval=None):
    expected={leg+'_'+j+'_joint' for leg in ['FL','FR','RL','RR'] for j in ['hip','thigh','calf','foot']}
    if len(names)!=16 or set(names)!=expected:raise ValueError('axis identity')
    if t.ndim!=1 or len(t)<2 or t.dtype.kind!='i' or (np.diff(t)<=0).any():raise ValueError('timestamp order')
    fields=(q,v,tau)
    if any(x.shape!=(len(t),16) or not np.isfinite(x).all() for x in fields):raise ValueError('invalid q, dq or tau')
    legs=np.array([not name.endswith('_foot_joint') for name in names])
    cut=np.flatnonzero(np.diff(t)>4_000_000)+1
    boundaries=np.r_[0,cut,len(t)]
    rows=[];actual=[];all_equal=0;leg_equal=0;total=0
    for a,b in zip(boundaries,boundaries[1:]):
        same=np.logical_and.reduce([np.diff(x[a:b],axis=0)==0 for x in fields])
        hold=np.r_[False,same[:,legs].all(1)]
        all_equal+=int(same.all(1).sum());leg_equal+=int(hold.sum())
        start=np.flatnonzero(np.diff(np.r_[0,hold,0])==1)
        end=np.flatnonzero(np.diff(np.r_[0,hold,0])==-1)
        # A full triple must be bounded by non-repeats on both sides.
        ix=start[(end-start==3)&(start>1)&(end<b-a)]
        k,predicted=forecast(ix,int(b-a))
        real={int(i) for i in ix if k is not None and i>k}
        predicted=set(predicted)
        total+=len(real)
        actual.extend([int(t[a+i]) for i in ix])
        rows.append(dict(begin=int(a),end_exclusive=int(b),start_ns=int(t[a]),end_ns=int(t[b-1]),
              gap_before_ms=float((t[a]-t[a-1])/1e6) if a else None,
              complete_triples=len(ix),prefix_last_packet=int(a)+k if k is not None else None,
              post_prefix=len(real),hits=len(real&predicted),missed=len(real-predicted),false_alarm=len(predicted-real),
              wheel_changed_at_each_repeat=sum(int((~same[i-1:i+2,~legs].all(1)).all()) for i in ix),
              mismatches=[int(a)+i for i in sorted(real^predicted)]))
    out=dict(frames=len(t),seconds=float((t[-1]-t[0])/1e9),gaps=len(cut),all_equal=all_equal,
        leg_equal=leg_equal,complete_triples=len(actual),post_prefix=total,
        hits=sum(r['hits'] for r in rows),missed=sum(r['missed'] for r in rows),
        false_alarm=sum(r['false_alarm'] for r in rows),blocks=rows)
    if interval:
        out['inside']=sum(interval[0]<=i<interval[1] for i in actual)
        out['outside']=len(actual)-out['inside']
    return out

def examine(path,interval=None):
    with path.open('rb') as file:
        h=hashlib.file_digest(file,'sha256').hexdigest()
        file.seek(0)
        with np.load(file,allow_pickle=False) as z:
            result=check(*(z[k] for k in ('send_ns','joint_names','q','dq','tau')),interval)
    return dict(sha256=h,**result)

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('scan PATH.npz')
    if sys.argv[1]=='full':
        from .context import HERE,load
        from s2r_passage.ground_raw import D,PINS
        path=D/'备份/全场母源.npz'
        start=load(HERE/'前缀/D12.json')['cut_ns']
        report=examine(path,(start,start+52200000000))
        if report['sha256']!=PINS[path]:raise ValueError('source mismatch')
    else:report=examine(Path(sys.argv[1]))
    print(json.dumps(report,indent=2,ensure_ascii=False))
