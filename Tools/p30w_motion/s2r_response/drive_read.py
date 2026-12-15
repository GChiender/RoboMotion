"""Open only the pinned archived C turns and uninterrupted D block."""
from pathlib import Path

import numpy as np
from s2r_transfer.sessions import FIELDS,DEVICE,URDF,SHA
from s2r_passage.ground_raw import PINS,NAMES,INPUT,FILES,D,PAD,sha
from s2r_pivot import free
from s2r_sweep.clock_math import jumps
from .drive_math import MS,LEG,index,phase,still,require,clock,components

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_response/drive'
FIELDS_STATE='q dq tau motor_temp pcb_temp state_num err_num heart'.split()

def check(state,mit):
    require(state.shape[1:]==(16,8) and mit.shape[1:]==(16,7)
          and np.isfinite(state).all() and np.isfinite(mit).all(),'field layout')
    require((state[:,:,5]==4096).all() and not state[:,:,6:].any(),'motor health or heart')
    require(jumps(mit)==0 and (mit[:,LEG,3]==80).all() and (mit[:,LEG,4]==9).all()
          and (mit[:,~LEG,3]==0).all() and np.isin(mit[:,~LEG,4],[3.,5.]).all()
          and np.isin(mit[:,LEG,5],[110.,150.]).all() and (mit[:,~LEG,5]==60.).all(),'MIT counter or gains')

def verify_pad(t,state,x,u):
    checked={}
    require(sha(PAD)==PINS[PAD],'main clip')
    with np.load(PAD) as clip:
        require(list(clip['joint_names'])==NAMES and list(clip['state_fields'])==FIELDS['state'].split()
              and list(clip['target_fields'])==FIELDS['target'].split(),'native layout')
        for kind,times,values in [('state',t,state),('target',x,u)]:
            src=clip[kind+'_board_ns']
            covered=(times>=src[0])&(times<=src[-1])
            times=times[covered];values=values[covered]
            checked[kind+'_cross']=len(times)
            require(checked[kind+'_cross']==24074,'short overlap')
            ids=src.searchsorted(times)
            np.testing.assert_array_equal(src[ids],times)
            np.testing.assert_array_equal(clip[kind][ids],values)
    return checked

def segment(key,r,g):
    f=D/'备份/全场母源.npz' if key=='D12' else INPUT/(FILES[key]+'.npz')
    require(sha(f)==PINS[f] and sha(URDF)==SHA,'locked source')
    a,b=map(int,g['t'][[0,-1]])
    lo,hi=r['send_ns'].searchsorted([a,b])
    first,last=r['raw_target_send_ns'].searchsorted([a-30*MS,b])
    require(lo>65 and first>0 and hi<=len(r['send_ns']),'history')
    hist=64
    pts=slice(lo-hist,hi)
    t0=r['send_ns'][pts];t=t0[hist:]
    x=r['raw_target_send_ns'][first:last]
    u=r['raw_target'][first:last]
    require(t[0]-a<=4*MS and b-t[-1]<=4*MS and b-x[-1]<=4*MS,'endpoints')
    clock(t0);clock(x)
    with np.load(f) as z:
        require(list(z['joint_names'])==NAMES and list(z['target_fields'])==FIELDS['target'].split(),'axes')
        state=np.stack([z[c][pts] for c in FIELDS_STATE],axis=2)
        np.testing.assert_array_equal(r['q'][pts],state[:,:,0])
        np.testing.assert_array_equal(r['dq'][pts],state[:,:,1])
    check(state,u)
    overlap=verify_pad(t,state[hist:],x[x>=a],u[x>=a]) if key=='D12' else {}
    rows=state[hist:]
    q=rows[:,:,0];v=rows[:,:,1];old=state[hist-1:-1,:,1]
    now=index(x,t,0)
    k=index(x,t,5*MS)
    p,z=components(u[k],q,v,old)
    previous=components(u[k-1],q,v,old)[0]
    # Predictors at the current feedback time. The shifted control uses velocity increments five packets older.
    shifted=-u[k,:,4]*(state[hist-5:-5,:,1]-state[hist-6:-6,:,1])
    groups=phase(t,u[now][:,~LEG,4],still(t0,state[:,:,1])[hist:])
    support=dict(series=key,**overlap,archive_name=f.name,source_sha=PINS[f],start_ns=a,end_ns=b,duration=(b-a)*1e-9,
         states=len(t),targets=int(np.sum(x>=a)),feedback_dt_max_ms=max(np.diff(t))/MS,
         mit_dt_max_ms=max(np.diff(x))/MS,heart_state_values=len(np.unique(rows[:,:,7])),
         mit_jumps=jumps(u),flags=int(np.sum(rows[:,:,6]!=0)),motor_min=np.min(rows[:,:,3]),motor_max=np.max(rows[:,:,3]),
         clipped_wheel_axis_samples=np.sum(abs(q[:,~LEG])>=12.499),at_limit=np.sum(abs(p)>=u[k,:,5]),
         cmd_age_ms=np.median(t-x[k])/MS,behind2=int((now-k==2).sum()),behind3=int((now-k==3).sum()),
         **{n:int(group.sum()) for n,group in groups.items()})
    require(not support['at_limit'],'saturation')
    return dict(key=key,summary=support,t=t,x=x,u=u,q=q,v=v,old=old,state=state,t0=t0,
                e=rows[:,:,2],k=k,p=p,z=z,w=previous-p,shifted=shifted,groups=groups)

def read(dev):
    for key,r,g,_ in free.source(free.DEV if dev else free.CHECK):yield segment(key,r,g)
