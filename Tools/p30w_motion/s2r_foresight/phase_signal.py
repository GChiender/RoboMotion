"""Offline scoring only. Never passed to the ONNX scheduler."""
import numpy as np
from s2r_still.real import score,require,MS
from .phase_math import estimate

SIGNS=np.array([.25,-.25,-.25,.25])


def pair(t,x,y,idx,floor):
    if idx[0]<0:
        return None,None,None,None,None,None,None
    if len(idx)!=50 or max(abs(np.diff(t[idx])-20*MS))!=0:
        raise ValueError('window')
    a,amp,power=estimate(x[idx],floor)
    b,mag,strength=estimate(y[idx],floor)
    delta=None if a is None or b is None else (b-a+.5)%1.-.5
    return a,b,amp,mag,power,strength,delta


def review(key,arm,r,a,windows,z,fire):
    t=a['t']
    obs=score.aligned(r,dict(t=t,axes=a['names'],tick=z['tick'],x=z['x'],mit=z['mit']))
    require(max(abs(obs['offset']))<=1,'clock skew')
    order=[list(r['joint_names']).index(n) for n in a['names'][:12]]
    target=r['raw_target'][obs['k']][:,order,0]
    changed=np.r_[False,np.max(abs(np.diff(target,axis=0)),axis=1)>1e-6]
    tick=z['tick']
    ct=r['cmd_t']
    cmd=r['cmd']
    edges=ct[(ct>=t[0])&(ct<=t[-1])&np.diff(cmd[:,2]!=0.,prepend=False)]
    require(len(edges)==2*len(windows),'edges')
    result=[]
    intros=[]
    for k,(name,mask) in enumerate(windows.items()):
        on,off=edges[2*k:2*k+2]
        prev=edges[2*k-1] if k else None
        dep=t.searchsorted(on)
        first=np.flatnonzero(mask)[0]+1
        active=(tick>=on)&(tick<off)&z['walk']
        ids=np.flatnonzero(active)
        entry=int(ids[0])
        second=entry+1+np.flatnonzero(fire[entry+1:])[0]
        prior=t[dep-1]
        row=dict(sequence=key,arm=arm,event=name,on_ns=on,off_ns=off,prev_off_ns=prev,
            rest_ms=None if prev is None else (on-prev)/MS,
            command_yaw=cmd[ct.searchsorted(on),2],entry_delay_ms=(tick[entry]-on)/MS,
            second_ms=(tick[second]-tick[entry])/MS,measured_second_ms=(tick[entry+1+np.flatnonzero(changed[entry+1:])[0]]-tick[entry])/MS,
            active=len(ids),missed=int(sum(active&~fire&changed)),extra=int(sum(active&fire&~changed)),
            last_grid_ns=prior)
        for kind,x,y,floor in [('leg',obs['actual'][:,8:12]@SIGNS,obs['sim'][:,8:12]@SIGNS,.01),
                                ('wheel',obs['actual'][:,12:]@SIGNS,obs['sim'][:,12:]@SIGNS,.2)]:
            row[kind+'_pre_real']=x[dep-1]
            row[kind+'_pre_sim']=y[dep-1]
            for label,end in [('prior',t.searchsorted(prev) if prev is not None else 0),
                              ('wait',dep),('first',first+50),('last',first+sum(mask)//50*50)]:
                idx=np.arange(end-50,end)
                fields=pair(t,x,y,idx,floor)
                intros.append(dict(sequence=key,arm=arm,event=name,channel=kind,window=label,
                    start_ns=t[idx[0]] if end>=50 else None,end_ns=t[end-1] if end>=50 else None,
                    real=fields[0],sim=fields[1],real_amplitude=fields[2],sim_amplitude=fields[3],
                    real_r2=fields[4],sim_r2=fields[5],offset=fields[6]))
        result.append(row)
    require(np.all(changed[[np.flatnonzero((tick>=v['on_ns'])&(tick<v['off_ns'])&z['walk'])[0] for v in result]]),'no change at entry')
    return result,intros
