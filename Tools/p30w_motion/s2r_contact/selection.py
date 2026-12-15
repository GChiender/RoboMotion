"""Determine wheel support proxies in raw board time. Keep the host jitter visible."""
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
from s2r_recheck.support import st,gravity,require,MS,sha,write
from s2r_transfer.timed import SHA
from s2r_rgb import contact as c
from .spin import runs,changes,forecast

LEGS=c.LEGS
W=[3,7,11,15]
I=.0089754
STEP=16

def mechanics(m,q,v,gyro):
    # Axle spin rate relative to the world equals rotor speed plus carrier projection.
    for leg in LEGS:
        j=m.joint(leg+'_foot_joint')
        b=m.body(leg+'_foot')
        require(abs(b.ipos[0])+abs(b.ipos[2])==0 and np.allclose(b.inertia,[I,.0047513,.0047513],rtol=0,atol=1e-10)
                and np.allclose(b.iquat,[2**-.5,0,0,2**-.5]) and np.all(j.axis==[0,1,0]),'not symmetric')
        for part in ['hip','thigh','calf','foot']:
            b=m.body(leg+'_'+part)
            k=m.joint(b.jntadr[0])
            require(np.all(b.quat==[1.,0.,0.,0.]) and np.all(k.axis==([1,0,0] if part=='hip' else [0,1,0])),'axes')
    zero=np.array([m.joint(l+'_hip_joint').qpos0[0] for l in LEGS])
    hip=q[:,0::4]-zero
    return v[:,1::4]+v[:,2::4]+np.cos(hip)*gyro[:,1,None]+np.sin(hip)*gyro[:,2,None]


def streams(raw,R,m,seg):
    a,b=raw['turn_command_board_ns'][seg]
    t=raw['state_board_ns']
    select=(t>=a+1_000*MS)&(t<b-1_000*MS)
    t=t[select]
    vals=c.observed(raw,t)
    require(len(t)>3000 and np.all(vals['state_age_ns']==0),'state')
    target_t=raw['target_board_ns']
    idx=(target_t>=t[0]-30*MS)&(target_t<=t[-1]+4*MS)
    clock=target_t[idx]
    tar=raw['target'][idx][:,W]
    require(np.all(tar[:,:,[0,2,3,4,5]]==[0,0,0,3,60]) and np.max(abs(tar[:,:,1]))<13.,'wheel mode')
    jit={}
    for k,limit in [('state',4),('target',4),('imu',10)]:
        stamps=raw[k+'_board_ns']
        lo,hi=stamps.searchsorted([t[0]-25*MS,t[-1]+5*MS])
        dt=np.diff(stamps[lo-1:hi+1])
        require(dt.min()>0 and dt.max()<=limit*MS,'board discontinuity')
        rx=np.diff(raw[k+'_host_mono_ns'][lo-1:hi+1])
        jit[k]=dict(board_max_ms=float(dt.max()/MS),host_over_20ms=int((rx>20*MS).sum()),host_max_ms=float(rx.max()/MS))
    q=vals['attitude'][:,[1,2,3,0]]
    vals['attitude']=gravity.rotate(q,R.T)[:,[3,0,1,2]]
    vals['omega']=vals['omega']@R.T
    proxy=c.geometry(m,vals)
    carrier=mechanics(m,vals['q'],vals['v'],vals['omega'])
    return dict(t=t,clock=clock,u=tar[:,:,1],v=vals['v'][:,W],tau=vals['effort'][:,W],
                link=carrier,**proxy),jit


def collect(path,frozen,seg,align=True):
    require(sha(path)==SHA,'source')
    meta=json.loads(frozen.read_text())
    with np.load(path) as f:raw={k:f[k] for k in f.files if k in ('state','target','imu','turn_command_board_ns',
        'joint_names','state_fields','target_fields','imu_fields') or k.endswith(('_board_ns','_host_mono_ns'))}
    require(meta['source']==SHA and meta['first_end']<raw['turn_command_board_ns'][0,0],'pre-turn reference')
    card,bots=st._load(st.SOURCE)
    require(card['urdf_sha256']=='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6','urdf')
    return streams(raw,np.array(meta['R']) if align else np.eye(3),bots['ref_j'].model,seg)


def samples(streams,gap=18.,votes=True,step=STEP):
    items=[]
    for seg,d in streams.items():
        for k in range(4):
            take=d['gap'][:,k]*1000>=gap
            if votes:take&=(d['balance'][:,k]<85)&(d['command'][:,k]<85)
            for a,b in runs(take,step+1,2):
                for i in range(a,b-step,step):
                    items.append([seg,k,i])
    require(len(items)>0,'empty windows')
    return np.array(items,dtype=int)


def bundle(streams,items,delay,step=STEP):
    cols={k:[] for k in ('t','v','link','u','next','ns','gap','balance','command')}
    for seg in np.unique(items[:,0]):
        d=streams[seg]
        cache={k:changes(d['t'],d['clock'],d['u'][:,k],round(delay*MS)) for k in range(4)}
        for _,k,i in items[items[:,0]==seg]:
            a=slice(i,i+step+1)
            cols['t'].append(d['t'][a])
            for name in ('v','link','gap','balance','command'):cols[name].append(d[name][a,k])
            for name,arr in zip(('u','next','ns'),cache[k]):cols[name].append(arr[i:i+step])
    require(np.all(np.diff(items[:,0])>=0),'order')
    return {key:np.array(values).T for key,values in cols.items()}


def rollout(z,params,leg=True):
    dt=np.diff(z['t'],axis=0)*1e-9
    slope=np.diff(z['link'],axis=0)/dt if leg else np.zeros_like(dt)
    return forecast(z['v'][0],dt,z['u'],z['next'],z['ns']*1e-9,slope,I,params)


if __name__=='__main__':
    f,g=map(Path,sys.argv[1:])
    streams={i:collect(f,g,i)[0] for i in [0,1]}
    for h in (10.,15.,18.,20.,25.):
        v=samples(streams,h)
        print(h,len(v),np.bincount(v[:,0]*4+v[:,1],minlength=8))
    z=bundle(streams,samples(streams),5)
    print(z['t'].shape)
