"""Choose timings with strictly pre-roll observations, then replay the frozen sample clock."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
from .repeat import (prior,source,DEV,CHECK,MS,require,sha,policy_clock,pf,table,policy,ARMS,policy_ticks)
from .context import HERE,write,load
from unittest.mock import patch
OPTIONS=[(0,1)]+[(a,b) for a in range(3) for b in range(3) if (a,b)!=(0,1)]

def prefix(key,r,start):
    tx=r['raw_target_send_ns'];u=r['raw_target']
    a,b=tx.searchsorted([start-1200*MS,start-100*MS])
    ids=prior.ticks(u[a:b])+a
    event=tx[ids]
    assert max(event)<start-100*MS
    update=np.arange(ids[0],ids[-1]+1,5)
    pre=tx[update[0]]-np.arange(160,0,-1)*10*MS
    cmd=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t'])
    shaped=pf.shape(cmd,np.r_[pre,tx[update]],1450,'sync')[160:][(ids-ids[0])//5]
    order=[list(r['joint_names']).index(n) for n in prior.Driver('zero').walk.names]
    truth=u[ids][:,order,:6]
    rows=[]
    for js,gs in OPTIONS:
        j=prior.prior(r['send_ns'],event,js,9*MS)
        k=prior.prior(r['raw_imu_send_ns'],event,gs,18*MS)
        imu=r['raw_imu'][k]
        from s2r_sweep.seeded import direction
        x=pf.Inputs(imu[:,3:6],-direction(imu[:,6:10]),r['q'][j][:,order],r['dq'][j][:,order],u[ids-1][:,order,:6])
        z=pf.predict(x,truth[:,12,4]==3,shaped,np.ones(len(ids),bool))
        delta=(z-truth)[event>=start-1000*MS]
        score=policy.score(delta)
        rows.append(dict(series=key,joint=js,imu=gs,cut_ns=int(start),last_ns=int(event[-1]),frames=len(delta),
           hits=score['active_hits'],leg=score['leg'],wheel=score['wheel'],cost=(score['leg']/1e-6)**2+(score['wheel']/1e-5)**2))
    return rows

def choose(rows):
    return min(rows,key=lambda z:(-z['hits'],z['cost']))

def execute(out):
    out.mkdir()
    policy_clock.WORK=HERE
    trials=[];records=[];pins={}
    for keys in (DEV,CHECK):
        for key,raw,args,_ in source(keys):
            rows=prefix(key,raw,args['t'][0])
            best=choose(rows)
            trials.extend([dict(**r,chosen=int(r is best)) for r in rows])
            print(key,best,flush=True)
            file=out/(key+'.json')
            write(file,best)
            pins[key]=sha(file)
            original=prior.prior
            def timing(t,event,skip,age):
                if t is raw['send_ns']:return original(t,event,best['joint'],9*MS)
                if t is raw['raw_imu_send_ns']:return original(t,event,best['imu'],18*MS)
                return original(t,event,skip,age)
            with patch.object(prior,'prior',timing):z=policy_ticks(key,raw,args)
            require(sha(file)==pins[key],'frozen')
            f=out/(key+'.npz')
            with f.open('xb') as fp:np.savez_compressed(fp,**z)
            h=sha(f)
            for m in ('direct','history','other','all'):
                mask=z['step']==m if m!='all' else np.ones(len(z['step']),bool)
                if not mask.any():continue
                for j,arm in enumerate(ARMS):
                    delta=z['pred'][j,mask]-z['raw'][mask]
                    same=(abs(delta[:,:12]).max(1)<=1e-6)&(abs(delta[:,12:]).max(1)<=1e-5)
                    records.append(dict(series=key,step=m,arm=arm,n=len(delta),exact=same.sum(),walking=z['walk'][mask].sum(),
                        different=(z['pred'][j,mask]!=z['pred'][0,mask]).any(1).sum(),
                        leg=np.mean(delta[:,:12]**2)**.5,wheel=np.mean(delta[:,12:]**2)**.5,source='前缀/'+f.name,digest=h))
            print(key,[(r['step'],r['n'],r['exact']) for r in records if r['series']==key and r['arm']=='raw'])
    table(out,'诊断',records)
    table(out,'选择',trials)
    write(out/'记录.json',dict(plan=sha(HERE/'前缀计划.md'),code=sha(Path(__file__)),frozen=pins))
if __name__=='__main__':execute(Path(sys.argv[1]))
