"""Independent raw threshold, clock segmentation and near-heartbeat negative control."""
import csv,json,sys
from pathlib import Path
import numpy as np
from .edge import AXES,MS,load,need,write,table,sha


def channel_hits(z,threshold):
    def find(x):
        return next((k for k in range(len(x)-2) if min(x[k:k+3])>=threshold),None)
    return find(z),find(-z)


def epochs(t,t0):
    r=((t-t0+3_500_000)%(10*MS)-5*MS)
    limits=np.r_[0,np.flatnonzero(np.abs(np.diff(r))>500_000)+1,len(t)]
    return list(zip(limits,limits[1:]))


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def clock_runs(n,t,ref,subset):
    values=(t-ref+3_500_000)%(10*MS)-5*MS
    runs=[]
    for i,(a,b) in enumerate(epochs(t,ref)):
        local=values[a:b]/MS
        runs.append(dict(source=n,scope=subset,epoch=i,origin_ns=ref,first_ns=t[a],last_ns=t[b-1],
          updates=int(b-a),first_offset_ms=(t[a]-ref)/MS,last_offset_ms=(t[b-1]-ref)/MS,
          period_before_ms=None if not a else (t[a]-t[a-1])/MS,median_ms=np.median(local),
          min_ms=min(local),max_ms=max(local),outside_half=sum(abs(local)>.5)))
    return runs


def verify(raw,judgment,extra):
    """Compute sign and thresholds directly from raw data. Re-read sampled windows independently."""
    t=raw['target_send_ns'];u=raw['target']
    c=raw['state_send_ns'];s=raw['state']
    expected=judgment['onset_status']
    tau=int(judgment['mit_ns'])
    k=AXES.index(judgment['joint'])
    a=t.searchsorted(tau)
    need(t[a]==tau and u[a,3,4]==3. and u[a-1,3,4]==5.,'walking entry')
    left=t.searchsorted(tau-30*MS)
    first=c.searchsorted(tau-30*MS)
    after=c.searchsorted(tau)
    base=s[first:after,k,:2]
    med=np.median(base,axis=0)
    thr=np.maximum(np.array([.0015,.02]),8.8956*np.median(abs(base-med),axis=0))
    np.testing.assert_allclose(thr,[float(judgment['threshold_q']),float(judgment['threshold_dq'])],atol=1e-12,rtol=0)
    def law(v):
        q,dq,ff,kp,kd,cap=v[:6]
        return float(np.clip(ff+(q-s[after-1,k,0])*kp+(dq-med[1])*kd,-cap,cap))
    change=law(u[a,k])-law(u[a-1,k])
    need(abs(change-float(judgment['baseline_demand_delta']))<1e-10,'demand direction')
    quiet=not any(abs(law(u[i,k])-law(u[i-1,k]))>1e-9 for i in range(left,a))
    step=next(i for i in range(a+1,len(t)) if abs(law(u[i,k])-law(u[i-1,k]))>1e-9)
    until=c.searchsorted(t[step])
    signed=np.sign(change)*(s[after:until,k,:2]-med)
    qpos,qneg=channel_hits(signed[:,0],thr[0])
    pos,neg=channel_hits(signed[:,1],thr[1])
    if not quiet:
        reason='前30ms指令重叠'
        need(expected=='ambiguous_command','prior motion')
    elif expected=='estimated':
        reason='同轴越阈'
        need(pos is not None and (qpos is None or qpos>pos) and judgment['channel']=='dq','first modality')
        need(all(v is None or v>=pos+3 for v in [qneg,neg]),'opposite first')
        p=after+pos
        need((c[p-1],c[p],c[p+2])==tuple(int(judgment[z]) for z in ['previous_ns','first_ns','confirm_ns']),'threshold time')
        need(c[p+2]<t[step] and c[p-1]>tau,'interval')
        np.testing.assert_allclose([(c[p-1]-tau)/MS,(c[p]-tau)/MS],
                                   [float(judgment[k]) for k in ('lower_ms','upper_ms')],rtol=0,atol=1e-10)
    elif expected=='opposite_motion':
        reason='反向先行'
        need(neg is not None or qneg is not None,'opposite')
    else:
        reason='下次更新前未持续越阈'
        need(expected=='ambiguous_command' and pos is None and qpos is None,'not confirmed')
    entry=dict(turn=judgment['turn'],joint=AXES[k],reason=reason,mit_ns=tau,prior_quiet=int(quiet),
        next_change_ns=t[step],baseline_dq=med[1],threshold_dq=thr[1],
        sustained_same_ms=(c[after+pos]-tau)/MS if pos is not None else None,
        sustained_reverse_ms=(c[after+neg]-tau)/MS if neg is not None else None)
    if expected=='estimated':
        last=t.searchsorted(c[p],'right')-1
        need(a<last<step and np.array_equal(u[last,:,:6],u[a,:,:6]),'heartbeat is not an update')
        entry.update(last_heartbeat_ns=t[last],identical_law_frames=last-a,
                     false_nearest_heartbeat_ms=(c[p]-t[last])/MS,
                     observed_ms=(c[p]-tau)/MS,host_difference_ms=(float(judgment['host_ms'])-(c[p]-tau)/MS))
    if k%4==3:
        for index in range(first,until):
            m=t.searchsorted(c[index],'right')-1
            extra.append(dict(turn=judgment['turn'],joint=AXES[k],enter_ns=tau,
                 relative_ms=(c[index]-tau)/MS,feedback_ns=c[index],position=s[index,k,0],
                 velocity=s[index,k,1],reported_effort=s[index,k,2],
                 signed_speed_delta=np.sign(change)*(s[index,k,1]-med[1]),threshold=thr[1],
                 preceding_mit_ns=t[m],heart=u[m,k,6],target_speed=u[m,k,1],target_ff=u[m,k,2],
                 target_damping=u[m,k,4],summary=reason))
    return entry


def run(inputs,path):
    groups,files=load(inputs)
    data=read(path/'起转128.csv')
    checks=[];frames=[];drift=[]
    for n,r,spans in groups:
        t=r['target_send_ns'];x=r['target']
        ref=int(spans[0][1][0])
        changes=(x[1:,:,:6]!=x[:-1,:,:6]).any(axis=(1,2))
        drift+=clock_runs(n,t[1:][changes],ref,'all_fields')
        for turn,(a,b) in spans:
            start=next(j for j in range(t.searchsorted(a),t.searchsorted(b)) if x[j,3,4]==3.)
            end=next(j for j in range(start,len(t)) if x[j,3,4]!=3.)
            q,dq=x[:,:,0],x[:,:,1]
            events=np.where(np.any(q[1:]!=q[:-1],axis=1)|np.any(dq[1:]!=dq[:-1],axis=1))[0]+1
            active=events[(events>=start)&(events<end)]
            need(np.all(np.where(np.arange(16)%4==3,dq[active]!=dq[active-1],q[active]!=q[active-1])),'not synchronous')
            drift+=clock_runs(turn,t[active],int(a),'walk_qdq')
            for row in [v for v in data if v['turn']==turn]:
                need(len(active)==int(row['updates']) and t[start]==int(row['mit_ns']),'wrong count')
                checks.append(verify(r,row,frames))
    need(len(checks)==128,'incomplete')
    table(path/'独立复算.csv',checks)
    table(path/'轮轴首窗.csv',frames)
    table(path/'相位分段.csv',drift)
    print(len(checks),len(frames),len(drift))


if __name__=='__main__':
    *args,dest=map(Path,sys.argv[1:])
    run(args,dest)
