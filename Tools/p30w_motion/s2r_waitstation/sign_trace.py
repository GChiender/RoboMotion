"""Retain velocity waveforms around raw command edges without re-fitting."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_wheelhold import roll,decay
from s2r_wheelhold.roll import require,sha,real,sim,lat,HERE,src
from s2r_wheelhold.parameters import LEFT,RIGHT
from s2r_station.lateral_math import held,MS
from .sign_math import opening,mode,assess
BASE=HERE.parent.parent/'task_p30w_s2r_waitstation/sign'
MODELS=('SR9',decay.FIX,'C05_v100')
CLIPS=LEFT+RIGHT
PIN='12c450fd4f92afb5eab23d6cb8b108f2051c5f491f0d980b918cec52952e552f'

def prior_folder(k,p):
    d=HERE/'校验'
    return (d/'变速' if p==MODELS[2] else d)/(k[0]+'移')

def solve(k,p):
    def integrate():
        arm=p if p!=MODELS[2] else decay.FIX
        r,a,z,f,previous=roll.predict(k,arm,INPUTS)
        *_,silent,_,_=roll.predict(k,arm,INPUTS,True)
        return r,a,z,f,previous,silent
    if p!=MODELS[2]:return integrate()
    class Decay(roll.Monitor):
        def step(self,m,d):
            if self.ready:m.dof_frictionloss[self.ids]=decay.limit(d.qvel[self.ids],*decay.GRID[p])
            super().step(m,d)
            if self.ready:require(np.array_equal(d.efc_frictionloss[self.ci],m.dof_frictionloss[self.ids]),'binding')
    with patch.object(roll,'Monitor',Decay):return integrate()

def verify(k,p,r,a,z,f,previous,silent):
    files=prior_folder(k,p)
    meta,=[d for d in real.load_rows(files/'预测.csv') if d['clip']==k and d['arm']==p]
    measured=dict(state_sha=real.fingerprint(z['history']),mit_sha=real.fingerprint(z['mit']),
         sensor_sha=real.fingerprint(z['sensor']),se2_sha=real.fingerprint(z['shaped']),
         command_sha=real.fingerprint(r['cmd_t'],r['cmd']),silent_sha=real.fingerprint(silent['history']),
         signal_sha=real.fingerprint(f),previous=previous,start_ns=int(a['t'][0]))
    require(all(meta[key]==str(value) for key,value in measured.items()) and previous<a['t'][0],'trace changed')
    return dict(clip=k,arm=p,**measured)

def worker(key):
    k,p=key
    r,a,z,f,previous,silent=solve(k,p)
    result=verify(k,p,r,a,z,f,previous,silent)
    row=INPUTS[2][k]
    on,off=int(row['start_ns']),int(row['stop_ns'])
    first,last=a['t'][0],a['t'][-1]
    m=r['raw_target_send_ns']
    j=r['send_ns']
    mt=(m>=first+12*MS)&(m<=last)
    jt=(j>=first+12*MS)&(j<=last)
    m,j=m[mt],j[jt]
    x=r['dq'][jt]
    order=[list(a['names']).index(axis) for axis in r['joint_names']]
    require(tuple(r['joint_names'])==tuple(src.NAMES) and len(set(order))==16,'axes')
    tx=first+np.arange(len(z['history']))*sim.STEP
    pred=held(tx,z['history'][:,26:][:,order],j,sim.STEP)
    quiet=held(tx,silent['history'][:,26:][:,order],j,sim.STEP)
    kd=z['mit'][:,order][:,3::4,4]
    sampled=held(z['tick'],kd,m,10*MS)
    limits=[mode(m,r['raw_target'][mt,3::4,4],on,off,4*MS),
        mode(m,sampled,on,off,4*MS),mode(np.asarray(z['tick']),kd,on,off,10*MS)]
    fixed={d['channel']:d for d in real.load_rows(prior_folder(k,p)/'边沿.csv') if d['clip']==k and d['arm']==p}
    for name,(lo,hi) in zip(('real','sim','native'),limits,strict=True):
        result[name+'_hold_ns']=lo
        result[name+'_walk_ns']=hi
        require(abs((hi-on)/MS-float(fixed['enter'][('same' if name=='sim' else name)+'_hi_ms']))<1e-9,'switch')
    edges=[]
    for i,axis in enumerate(src.NAMES):
        old=fixed[axis]
        e=opening(j,x[:,i],on,min(off,limits[0][1]+300*MS))
        h=opening(j,pred[:,i],on,min(off,limits[1][1]+300*MS))
        stale=opening(j,quiet[:,i],on,on+300*MS)['status']
        require(stale==old['silent_status']=='no_crossing','negative control')
        d=dict(clip=k,arm=p,axis=axis,kind='wheel' if i%4==3 else 'leg',on_ns=on)
        for name,event,saved in [('real',e,'real'),('sim',h,'same')]:
            require(event['status']==old[saved+'_status']=='observed','edge unavailable')
            for field,stamp in [('lo','previous'),('hi','first'),('confirm','confirm')]:
                ns=event[stamp+'_ns']
                require(abs((ns-on)/MS-float(old[saved+'_'+field+'_ms']))<1.e-9,'different first event')
                d[name+'_'+stamp+'_ns']=ns
            d[name+'_first_sign']=event['first_sign']
            d[name+'_direction']=event['direction']
            for index,speed in enumerate(event['triplet']):d[name+'_dq'+str(index)]=speed
        d.update(assess(e,h,*limits,True))
        require(d['screen4']==old['screen4'] and all(abs(d[field+'_ns']/MS-float(old[label]))<1.e-9
              for field,label in [('delta','error_ms'),('lo','lo_ms'),('hi','hi_ms')]),'changed bracket')
        edges.append(d)
    print('MATCH',k,p,sum(r['strict'] for r in edges),flush=True)
    return result,edges

def execute(n):
    global INPUTS
    require(1<=n<=3 and sha(HERE.parent/'SHA256SUMS')==PIN,'prior or jobs')
    INPUTS=roll.prepare()
    with ProcessPoolExecutor(n) as pool:
        return list(pool.map(worker,[(k,p) for k in CLIPS for p in MODELS]))
