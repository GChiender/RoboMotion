"""Independent checks of the active grant, sensor veto and movement after a stop request."""
from itertools import pairwise
from math import hypot
import numpy as np
from .source import require
def authorize(events,c,sensors):
    require(np.all(np.diff(c[:,0])==20) and np.array_equal(sensors[:,0],c[:,0]+20),'clock')
    expected=np.full(len(c),-1,dtype=int)
    current=None
    cursor=-1
    for i,e in enumerate(events):
        if i:
            prev=events[i-1]
            require(e['ms']>prev['ms'] and (e['job']!=prev['job'] or e['ms']-prev['ms']==200),'observations')
            if e['job']!=prev['job']:require(prev['status']=='CANCELLED','old order')
        state=e['status']
        if state=='ACCEPTED':
            require(e['stopped'] and current is None and e['active'] and not e['block'],'grant')
            current=e['active']
            start=e['ms']
            cursor+=1
        if current:
            require(current==e['active'] and (e['ms']-start<30000 or state=='REVIEW'),'clock/id')
        if state in ('ACCEPTED','RUNNING'):
            require(current and not e['block'],'no grant')
            j=int((e['ms']-c[0,0])/20)
            expected[j:j+10]=cursor
        if state in ('STEP_DONE','COMPLETED'):
            require(e['stopped'] and current,'receipt')
        if state in ('CANCELLED','COMPLETED','STEP_DONE','REVIEW'):current=None
    have=c[:,1]>=0
    require(np.array_equal(c[have,1],expected[have]),'outside grant')
    veto=np.r_[False,sensors[:-1,6].astype(bool)]
    require(not np.any(have&veto) and np.all(c[~have,5:8]==0.),'active despite veto')
    lim=np.array([.02,.02,.04])
    before=np.vstack((np.zeros((1,3)),c[:-1,2:5]))
    require(np.allclose(before+np.clip(c[:,5:8]-before,-lim,lim),c[:,2:5],atol=1e-10,rtol=0),'ramp')
    return int(have.sum())

def brake(d,raw,c,s):
    start=d['trigger']
    if start is None:return None
    stop=d['stop']
    if not stop:return None
    i=(stop['request']+3200)//20
    limit=(stop.get('resume',d['ms'])+3200)//20
    require((s[i-1,6]==1) and not (s[160:i-1,6]>0).any() and (c[i:limit,1]==-1).all(),'fault onset')
    zeros=np.where((c[i:limit,2:5]==0.).all(axis=1))[0]
    require(len(zeros)>0 and int(zeros[0])*20+20==stop['zero']-stop['request'],'zero clock')
    v=np.linalg.norm(raw[i:limit+1,7:9],axis=1)
    ok=(v<=.01)&(abs(raw[i:limit+1,12])<=.05)
    wins=np.flatnonzero(np.convolve(ok.astype(int),np.ones(25,dtype=int),mode='valid')==25)
    trigger=(start+3200)//20
    require(len(wins)>0,'no sustained stop')
    k=i+int(wins[0])+24
    last=int(wins[-1])+24
    drift=np.linalg.norm(raw[i:k+1,:2]-raw[i,:2],axis=1)
    path=np.linalg.norm(np.diff(raw[trigger:k+1,:2],axis=0),axis=1)
    by_request=np.linalg.norm(np.diff(raw[i:k+1,:2],axis=0),axis=1)
    matched=[e for e in d['events'] if e['active']==stop['action'] and e['status']=='HOLD']
    require(matched and matched[0]['ms']-stop['request']<200,'missing HOLD')
    if 'resume' in stop:
        clean=[e['ms'] for e in matched if e['ok']]
        require(len(clean)>=10 and clean[-10:]==list(range(stop['resume']-2000,stop['resume'],200))
            and last==len(v)-1 and not s[limit-101:limit,6].any(),'resume evidence')
    return dict(trigger=start,request=stop['request'],reason=stop['reason'],v0=float(v[0]),
        notice_ms=stop['request']-start,hold_ms=stop['hold']-stop['request'],
        zero_ms=int(zeros[0])*20,measured_ms=stop['stopped']-stop['request'],
        sustained_ms=(k-i)*20,from_trigger_ms=k*20-3200-start,stop_mm=1000*by_request.sum(),
        max_mm=1000*drift.max(),from_trigger_mm=1000*path.sum(),resume_ms=stop.get('resume',-1),
        end_stable=int(last==len(v)-1),release_ms=stop['resume']-stop['request'] if 'resume' in stop else None)
