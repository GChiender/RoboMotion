"""Logged prelude vs initial state, fixed prefix clocks and paired feedback."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
from . import plant as model
from .plant import (require,sim,previous,real,BASE,STEP,MS,FIT,PROBES,AXES,source,save,load,sha,audit)

def ages(t0,joint,imu,j,g):
    require(joint[-1]<t0 and imu[-1]<t0,'future')
    ticks=t0+np.arange(-20,0)*10*MS+MS*3//2
    result=[]
    for t,gap,limit,reserve in ((joint,4,7,j),(imu,10,16,g)):
        require(np.diff(t[t.searchsorted(ticks[0])-2:]).max()<=gap*MS,'prelude gap')
        age=ticks-t[previous(t,ticks,reserve=1000*reserve,limit=limit*MS)]
        result.append(int(np.floor(np.median(age)/STEP+.5)))
    require(all(0<a<20 for a in result),'age')
    return tuple(result)

def aligned(t0,ms,n):
    if ms not in (2590,2190,1790) or n<200:raise ValueError('unregistered prelude')
    return t0-ms*MS+np.arange(n+(ms+19)//20)*20*MS

def choice(root):
    folder=root/'相位'
    ref=load(folder/'冻结.json')
    require(ref['source']==sha(folder/'标定.csv') and ref['code']==sha(Path(__file__).with_name('phase.py')),'clock selection')
    fixed=ref['result']
    return fixed['joint_us'],fixed['imu_us']

def timed(panel):
    r,a=source(panel[0]);t=a['t'][0]
    prev=lambda field:r[field][:r[field].searchsorted(t)]
    return ages(t,prev('send_ns'),prev('raw_imu_send_ns'),*panel[1])

def autonomous(job):
    key,option=job
    # Register one prespecified pair, independently calculated using only past board timestamps.
    with patch.object(model,'CANDIDATES',[option]):
        return model.run((key,option,0,False))

@contextmanager
def observations(params):
    original=model.feed_data
    def fresh(r,runner,p):
        before,clocks,actual=original(r,runner,p)
        ticks=runner.ticks
        tx,ti=r['send_ns'],r['raw_imu_send_ns']
        j=previous(tx,ticks,reserve=params[0]*1000,limit=7*MS)
        k=previous(ti,ticks,reserve=params[1]*1000,limit=16*MS)
        v=r['raw_imu'][k]
        channels=(v[:,3:6],sim.prior.past._gravity(v),r['q'][j][:,p],r['dq'][j][:,p],before[-1])
        clocks[:,1]=tx[j];clocks[:,2]=ti[k]
        return channels,clocks,actual
    with patch.object(model,'feed_data',fresh):yield

def recalculated(job):
    m,p=job
    with observations(p):return model.run(('C184',BASE,m,True))

def early(ms):
    r,a=source('D12')
    t0=a['t'][0]
    axis=aligned(t0,ms,len(a['t']))
    a2=dict(a,t=axis)
    require(np.array_equal(a['cmd']['cmd'],r['cmd']) and np.array_equal(a['cmd']['cmd_board_ns'],r['cmd_t']),'prelude')
    with patch.object(model,'source',lambda _:(r,a2)):
        _,_,p,z,_,last=model.engine('D12',BASE,0,False)
    offset=ms*MS//STEP
    keep=len(a['t'])*40
    x=z['history'][offset:offset+keep]
    require(axis[0]+offset*STEP==t0 and len(x)==keep and last<axis[0],'window')
    grid=t0+np.arange(keep)*STEP
    k=z['tick'].searchsorted(t0)
    require(z['tick'][k]==t0+1500000,'phase')
    rows=[];axes=[]
    jt,ti=r['send_ns'],r['raw_imu_send_ns']
    for duration in [400,4000,keep*STEP//MS]:
        end=t0+duration*MS
        ji=slice(*jt.searchsorted([t0,end]))
        ii=slice(*ti.searchsorted([t0,end]))
        truth=r['raw_imu'][ii]
        y=model.sample(grid,x,jt[ji],STEP)
        d=np.c_[y[:,10:22]-r['q'][ji][:,p[:12]],y[:,38:42]-r['dq'][ji][:,p[12:]]]
        yimu=model.sample(grid,x,ti[ii],STEP)
        _,_,tilt=model.pose(ti[ii],truth,yimu)
        m=model.angles({},r,dict(history=x),grid,t0,end)
        rows.append(dict(pre_ms=ms,begin=axis[0],seed=last,elapsed_ms=duration,peak_deg=max(tilt),
            leg=real.rms(d[:,:12]),wheel=real.rms(d[:,12:]),**m,source=real.fingerprint(r['cmd_t'],r['cmd']),
            state_sha=real.fingerprint(x),steps=len(z['history']),mit_sha=real.fingerprint(z['mit'])))
        axes.extend(dict(pre_ms=ms,elapsed_ms=duration,axis=name,unit='rad' if j<12 else 'rad/s',
                  rmse=real.rms(d[:,j])) for j,name in enumerate(AXES))
    return rows,axes

def inputs():
    r,a=source('D7');t=a['t'][0]
    records=[]
    for mark in range(-2600,400,100):
        rec=dict(start_ms=mark,end_ms=mark+100)
        def span(k):return slice(*r[k].searchsorted(t+np.array([mark,mark+100])*MS))
        for key in ('cmd','pad'):
            v=r[key][span(key+'_t')]
            rec[key+'_n']=len(v)
            for i,label in enumerate('xyw'):
                rec[key+'_'+label]=v[np.argmax(np.abs(v[:,i])),i] if len(v) else None
        window=span('send_ns')
        rec.update(dq_abs_max=abs(r['dq'][window]).max(),imu_z_max=abs(r['raw_imu'][span('raw_imu_send_ns'),5]).max())
        records.append(rec)
    return records

def run(root,n):
    config=choice(root)
    extra=root/'前史';extra.mkdir()
    save(extra,'手柄',inputs())
    with ProcessPoolExecutor(n) as pool:
        runs=list(pool.map(early,[2590,2190,1790]))
        save(extra,'提前起算',[r for a,b in runs for r in a])
        save(extra,'提前逐轴',[r for a,b in runs for r in b])
        print('prelude',len(runs),flush=True)
        cases=(*FIT,'D12')
        settings=list(pool.map(timed,[(key,config) for key in cases]))
        print('ages',settings,flush=True)
        groups=list(pool.map(autonomous,zip(cases,settings)))
        save(extra,'开局时序',[r for r,_,_ in groups])
        save(extra,'开局逐轴',[x for _,rows,_ in groups for x in rows])
        results=list(pool.map(recalculated,[(i,config) for i in range(64)]))
    ref=real.load_rows(root/'信号/试验.csv')
    require(results[0][0]['history']==next(r['history'] for r in ref if r['clip']=='C184' and r['mask']=='0'),'control')
    frozen=real.load_rows(root/'相位/复验.csv')
    v,=[r for r in frozen if r['clip']=='C184' and int(r['imu_us'])>=0]
    require(results[-1][0]['matches']==int(v['hits']),'input parity')
    save(extra,'修正信号',[r for r,_,_ in results])
    save(extra,'修正逐轴',[x for _,rows,_ in results for x in rows])
    save(extra,'修正时标',results[0][2])
    prev=real.load_rows(root/'信号/时标.csv')
    now=real.load_rows(root/'相位/明细.csv')
    for key in ('D7','D9'):
        a=[(r['tick'],r['imu'],r['joint']) for r in prev if r['clip']==key]
        b=[(r['tick'],r['imu'],r['joint']) for r in now if r['clip']==key and int(r['imu_us'])>=0]
        require(a==b and len(a)>0,'D packets')
    print('C184 new peak',results[-1][0]['peak_deg'])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
