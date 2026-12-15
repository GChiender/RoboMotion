"""Estimate only sampled motion. Differences between the simulated branches are diagnostic."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
import joint_response as jr
from s2r_cycle.edge_audit import compare,verify,SIGN
from s2r_clock.edge import C,D,MS,need,write,table,quality
from s2r_margin.gravity import sample
from .edge_roll import legacy
from .edge_probe import inspect


def get(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)


def competition(t,u,at,q,dq):
    k=int(t.searchsorted(at))
    need(0<k<len(t)-1 and t[k]==at,'command absent')
    e=jr._effort(u,q,dq)
    prev=np.flatnonzero(np.abs(np.diff(e[:k]))>1e-9)+1
    post=np.flatnonzero(np.abs(np.diff(e[k:]))>1e-9)+1+k
    cols=np.flatnonzero(u[k]!=u[k-1])
    last=prev[-1] if len(prev) else None
    fields=lambda idx:','.join(name for name,b,c in zip(jr.CONTROL,u[idx-1],u[idx]) if b!=c)
    return dict(previous_ms=(at-t[last])/MS if last is not None else None,
                previous_fields=fields(last) if last is not None else None,
                prior30_changes=int(sum(t[prev]>=at-jr.BASELINE_NS)),
                prior_peak_Nm=max(abs(np.diff(e[:k]))[t[1:k]>=at-jr.BASELINE_NS],default=0.),
                drive_step_Nm=e[k]-e[k-1],changed_fields=fields(k),fields_changed=len(cols),
                next_ms=(t[post[0]]-at)/MS if len(post) else None)


def detail(w,j,metric,turn,branch):
    t,u,at=w['target_send_ns'],w['target'],int(w['at'])
    jt,q,v=w['send_ns'],w['q'],w['dq']
    pre=(jt>=at-jr.BASELINE_NS)&(jt<at)
    m=jt.searchsorted(at)-1
    a=t.searchsorted(at)
    sign=v[pre,j]
    diag=competition(t,u[:,j],at,q[m,j],np.median(sign))
    need(abs(diag['drive_step_Nm']-metric[SIGN])<1.e-9,'different effective command')
    reason=metric['status']
    if reason=='ambiguous_command':
        reason='before' if diag['prior30_changes'] else 'next'
    verify(jt,at,metric)
    span=metric.get('interval_ms') or [None,None]
    return dict(turn=turn,joint=w['joint_names'][j],source=branch,at_ns=at,
                group=['hip','thigh','calf','wheel'][j//4],
                status=metric['status'],reason=reason,channel=metric['channel'],
                first_ns=metric['first_feedback_ns'],confirm_ns=metric['confirmation_ns'],
                lo_ms=span[0],hi_ms=span[1],q_limit=metric['q_threshold_rad'],dq_limit=metric['dq_threshold_rad_s'],
                baseline_v=np.median(sign),peak_v=max(abs(sign)),old_ff=u[a-1,j,2],new_ff=u[a,j,2],
                old_goal=u[a-1,j,int(j>=12)],new_goal=u[a,j,int(j>=12)],
                simultaneous=int(np.any(u[a]!=u[a-1],axis=1).sum()),**diag)


def event(w):
    need(len(w["joint_names"])==len(set(w["joint_names"]))==16,"invalid axes")
    at=int(w['at'])
    k=w['target_send_ns'].searchsorted(at)
    changes=[]
    for j,name in enumerate(w['joint_names']):
        for i in np.flatnonzero(w['target'][k,j]!=w['target'][k-1,j]):
            changes.append(dict(send_ns=at,joint=name,field=jr.CONTROL[i]))
    need(len({r['joint'] for r in changes})==16,'simultaneous')
    return dict(changes=changes)


def aligned(real,z,branch):
    at=int(z['edge'])
    jt=real['send_ns']-int(real['at'])+at
    start,end=z['t'][[0,-1]]
    jt=jt[(jt>=start)&(jt<=end)]
    val=sample(z['t'],z['x'],jt)
    if branch=='tape':
        mt,u=z['tick'],z['mit']
        need(at==real['at'] and np.array_equal(mt,real['target_send_ns'])
             and np.array_equal(u,real['target']),'MIT mismatch')
    else:
        mt=np.arange(at-100*MS,at+63*MS,2*MS)
        u=z['mit'][z['tick'].searchsorted(mt,'right')-1]
    return dict(joint_names=real['joint_names'],target_fields=jr.CONTROL,send_ns=jt,
                q=val[:,:16],dq=val[:,16:],at=at,target_send_ns=mt,target=u)


def test_counter(w,z,j,r):
    at=int(w['at'])
    jt=w['send_ns']
    prior=(jt>=at-jr.BASELINE_NS)&(jt<at)
    support=z['variant_t']
    boundary=int(at+20*MS)
    next_clock=r['next_ms']
    if next_clock is not None:boundary=min(boundary,at+round(next_clock*MS))
    stamps=jt[(jt>=at)&(jt<boundary)]
    center=np.median(w['dq'][prior,j])
    # Reuse the untouched uniform-grid prehistory up to the first integration step.
    x0=z['x'][z['t']<support[0],16+j]
    t0=z['t'][z['t']<support[0]]
    tv=np.r_[t0,support]
    values=z['variants'][[0,2+j,18+j,1],:,16+j]
    y=np.column_stack((np.tile(x0,(4,1)),values))
    y=sample(tv,y.T,stamps).T
    np.testing.assert_array_equal(y[0],w['dq'][jt.searchsorted(stamps),j])
    m=inspect(stamps-at,boundary-at,y-center,np.sign(r['drive_step_Nm']),r['dq_limit'])
    if r['status']=='estimated' and r['channel']=='dq':
        need(m['full_ms']==r['hi_ms'],'crossing mismatch')
    return dict(turn=r['turn'],joint=r['joint'],source=r['source'],group=r['group'],
                status=r['status'],window_ms=(boundary-at)/MS,feedback_samples=len(stamps),**m)


def compatible(axis,a,b):
    test=compare(axis,a,b)
    # Both sides estimated and same sign alone do not make a valid MIT pair.
    if test['reason']=='paired' and (a['channel']!='dq' or not axis.endswith('_foot_joint')):
        return dict(reason='not_active_wheel')
    return test


def one(path,turn,truth):
    real=get(path/f'{turn}_real.npz')
    tape=get(path/f'{turn}_tape.npz')
    free=get(path/f'{turn}_free.npz')
    at=int(real['at'])
    joint=real['joint_names']
    rr=[];effects=[];pairs=[]
    data={'real':real,'tape':aligned(real,tape,'tape'),'free':aligned(real,free,'free')}
    scored={}
    sim=dict(joint_names=joint,t_ns=tape['t'],q=tape['x'][:,:16],dq=tape['x'][:,16:])
    shared=jr.estimate_response(real,event(real),sim)['joints']
    for label,w in data.items():
        records=jr.estimate_response(w,event(w))['joints']
        scored[label]=[r['real'] for r in records]
        for j,n in enumerate(joint):
            need(records[j]['joint']==n,'axis order')
            m=scored[label][j]
            d=detail(w,j,m,turn,label)
            rr.append(d)
            if label=='real':
                old=truth[turn,n]
                need(m['status']==old['onset_status'] and at==int(old['mit_ns']),'legacy status')
                if old['observable']=='1':
                    need(m['channel']=='dq' and m['first_feedback_ns']==int(old['first_ns']) and
                         m['confirmation_ns']==int(old['confirm_ns']) and
                         m['interval_ms']==[float(old['lower_ms']),float(old['upper_ms'])],'legacy timing')
            else:
                effects.append(test_counter(w,tape if label=='tape' else free,j,d))
            if label in ('real','tape'):
                same=shared[j]['real' if label=='real' else 'sim']
                need(m==same,'reference sample grid')
    for j,n in enumerate(joint):
        a,b,c=(scored[k][j] for k in ('real','tape','free'))
        outcome=compatible(n,a,b)
        on=real['target_send_ns'].searchsorted(at)
        sid=free['tick'].searchsorted(int(free['edge']))
        same=np.array_equal(real['target'][on-1:on+1,j],free['mit'][sid-1:sid+1,j])
        pairs.append(dict(turn=turn,joint=n,group=rr[j]['group'],at_ns=at,
             real_status=a['status'],real_ms=a['delay_ms'],tape_status=b['status'],tape_ms=b['delay_ms'],
             free_status=c['status'],free_ms=c['delay_ms'],free_equal_mit=int(same),
             free_shift_ms=(int(free['edge'])-at)/MS,first_step_ms=(int(tape['variant_t'][0])-at)/MS,
             independent=int(rr[j]["simultaneous"]==1),**outcome))
    return rr,effects,pairs


def run(path,output=None):
    prior=legacy()
    blocks=[[],[],[]]
    for turn in C+D:
        for bb,rr in zip(blocks,one(path,turn,prior),strict=True):bb.extend(rr)
    events,effects,pairs=blocks
    need([len(k) for k in blocks]==[384,256,128],'coverage')
    for branch in ['real','tape','free']:
        print(branch,Counter((e['group']=='wheel',e['reason']) for e in events if e['source']==branch))
    print('pairs',Counter(r['reason'] for r in pairs))
    if output:
        for name,rows in zip(['时延','干预','配对'],blocks,strict=True):table(output/(name+'.csv'),rows)
    return blocks


if __name__=='__main__':
    dest=Path(sys.argv[1])
    run(dest,dest if len(sys.argv)>2 else None)
