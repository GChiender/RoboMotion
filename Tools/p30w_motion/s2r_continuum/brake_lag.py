"""Additional fixed 5 ms interventions with unchanged published commands."""
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import mean
import numpy as np
from .brake_extra import delivery,contributions,DELAY
from .brake_run import (s,TRAIN,TEST,AXES,COAST,world,read,save,sha,real,LAG,MS,STEP,
    held,vertical,coast,coast_source,base,NAMES,rms,require,sample,estimated,simulate,before,
    HERE,SCALE_SOURCE,write)


def one(inputs):
    row,anchors=inputs
    key=row['key'];hold=int(row['hold']);sign=int(row['sign'])
    locks=json.loads((COAST/'补充来源.json').read_text())
    old=locks.copy()
    data,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    require(not any(x['unequal'] for x in mirror) and locks==old,'mismatched duplicate')
    jt,j,_=data['state'];it,imu,_=data['imu'];mt,u,_=data['target']
    perm=base.order(NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    ii,jj=s.locate(it,jt,hold,120*MS,10*MS,4*MS)
    at=it[ii]
    w,ids=world()
    origin,_=s.initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1];z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    v=np.c_[j[st,:12,0],j[st,12:,1]]
    grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
    cur=held(mt,u[:,:,:6],grid,LAG)
    lag=LAG.copy()
    lag[-4:]=DELAY
    late=held(mt,u[:,:,:6],grid,lag)
    n,a,b=before(grid,it,jt,hold)
    goal=estimated(w,imu[a:a+1],j[b:b+1])[0,1]
    base_t=grid.searchsorted(hold)
    q=mt.searchsorted(hold)
    require(mt[q]==hold,'event anchor')
    summary=[];axis=[];shares=[]
    for mode in ('edge','all'):
        sent=mt.copy()
        sent[(q if mode=='edge' else 0):]+=DELAY
        sel=sent.searchsorted(grid,'right')-1
        require(sel.min()>=0 and (np.diff(sel)>=0).all(),'causal delivery')
        for patch in (0,1):
            chosen=[]
            for mask in range(16):
                tape=delivery(mask,mode,grid,mt,hold,cur,late)
                for wheel in range(4):
                    k=wheel+12
                    expected=u[sel,k,:6] if mask&(1<<wheel) else cur[:,k]
                    require(np.array_equal(tape[:,k],expected),'changed values')
                x,tau,imp,details=simulate(w,ids,origin,tape,n,goal,patch)
                track=real.fingerprint(x,tau)
                if not mask:
                    require(track==anchors[patch],'baseline')
                    x0=x;tau0=tau
                if mode=='edge':
                    require(np.array_equal(tau0[:base_t],tau[:base_t]) and
                            np.array_equal(x0[:base_t+1],x[:base_t+1]),'history')
                view=sample(grid,x,t,STEP)
                virtual=np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]]
                angles=coast.angles(t,virtual)
                tilt=np.degrees(np.arccos(np.clip((vertical(virtual[:,6:])*vertical(z[:,6:])).sum(axis=1),-1,1)))
                axes=sample(grid,x,times,STEP)
                err=np.c_[axes[:,10:22],axes[:,38:42]]-v
                sim=sign*angles[-1,0]
                common=dict(key=key,mode=mode,correct=patch,mask=mask)
                item=dict(**common,measured=truth[-1],sim=sim,err=sim-truth[-1],abs_deg=abs(sim-truth[-1]),
                        pre=details['pre'],kick=details['impulse'],yaw_rms=rms(angles[:,0]*sign-truth),
                        tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                        gyro=rms(view[:,7:10]-z[:,3:6]),trace=track,target=real.fingerprint(grid,tape))
                chosen.append(item);summary.append(item)
                if mask==15:
                    axis.extend(dict(**common,axis=name,rmse=rms(err[:,k]),peak=max(abs(err[:,k])))
                                for k,name in enumerate(AXES))
            for metric in ['err','abs_deg','leg','wheel','gyro','tilt']:
                vec=np.array([r[metric] for r in chosen])
                shares.append(dict(key=key,mode=mode,correct=patch,metric=metric,base=vec[0],all=vec[-1],
                                 **dict(zip(['FL','FR','RL','RR'],contributions(vec)))))
    return summary,axis,shares


def run(dest,source):
    require(json.loads(SCALE_SOURCE.read_text())['lag_ms']*MS==DELAY,'old clock')
    records={r['key']:r for r in read(COAST/'动作.csv') if r['grade']=='全段'}
    anchor={(r['key'],r['arm']):r['trace'] for r in source['回放']}
    out={'校时':[],'校时逐轴':[],'分摊':[]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in [TRAIN,TEST]:
            jobs=[(k,(records[k],(anchor[k,'base'],anchor[k,'align0']))) for k in group]
            for key,rows in zip(group,pool.map(one,[args for k,args in jobs]),strict=True):
                for name,values in zip(out,rows,strict=True):
                    out[name].extend(values)
                print('lag',key,flush=True)
            if group==TRAIN:
                save(dest/'C组校时.csv',out['校时'])
                write(dest/'追加冻结.json',dict(plan=sha(HERE/'时差计划.md'),delay_ns=DELAY,
                                              training=sha(dest/'C组校时.csv'),first=sha(dest/'冻结.json')))
    for k,v in out.items():save(dest/(k+'.csv'),v)
    return out
