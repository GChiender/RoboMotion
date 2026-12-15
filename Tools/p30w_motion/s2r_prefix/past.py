"""Recover the pre-start standing policy and actuator history on the board clock."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s2r_contact import policy_clock as clock
from s2r_contact.policy import prior, MS, require
from s2r_cycle.reclock import PHASE

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_prefix/past'
LAG_US=1450


def _slice(raw,key,stop,n):
    t=raw[key]
    require(t.ndim==1 and t.dtype.kind=='i','board stamps')
    end=t.searchsorted(stop)
    require(end>=n,'insufficient '+key)
    use=slice(end-n,end)
    y=t[use]
    require(y[-1]<stop and (np.diff(y)>0).all(),'clock '+key)
    return use,y


def _gravity(imu):
    q=imu[:,6:10]
    norm=np.linalg.norm(q,axis=1,keepdims=True)
    require(np.all(abs(norm-1)<.02),'IMU quaternion')
    a,b,c,d=(q/norm).T
    return -np.stack([2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)],axis=1)


def _shaped(raw,start):
    # Same 300 prefix ticks as policy_closed.free, excluding the simulated future.
    ticks=start+PHASE-np.arange(300,0,-1)*10*MS
    t=raw['cmd_t']
    left=t.searchsorted(ticks[0]-LAG_US*1000)-1
    right=t.searchsorted(ticks[-1]-LAG_US*1000)
    require(0<=left<right and np.all(np.diff(t[left:right])<=50*MS),'SE2 gap')
    prefix=dict(cmd=raw['cmd'][left:right],cmd_board_ns=t[left:right])
    requests=clock.full_request(prefix,ticks,LAG_US)
    require(np.isfinite(requests).all(),'SE2')
    with patch.object(clock,'WORK',HERE):
        values=clock.smooth(requests,True)
    require((np.sum(values[-11:]**2,axis=1)<=prior.CFG['cutoff_value']).all(),'nonstanding profile')
    return values[-10::2].copy(),t[right-1]


def _context(raw,args):
    start=int(args['t'][0])
    names=tuple(args['names'])
    driver=prior.Driver('zero')
    require(names==driver.walk.names and len(raw['joint_names'])==len(set(raw['joint_names']))==16,'axis order')
    order=[list(raw['joint_names']).index(n) for n in names]
    sl,mt=_slice(raw,'raw_target_send_ns',start,60)
    packets=raw['raw_target'][sl][:,order]
    require(packets.shape==(60,16,7) and np.max(np.diff(mt))<=4*MS and start-mt[-1]<2*MS,'MIT gap')
    ids=prior.ticks(packets)
    require(np.array_equal(ids,np.arange(10,60,10)) and
            np.max(abs(mt[ids]-(start+PHASE-np.arange(5,0,-1)*20*MS)))<MS,'unexpected policy times')
    require((packets[:,12:,4]==prior.CFG['cutoff_kd']).all() and not np.any(packets[:,12:,:2]),'stand mode')
    require(np.all(packets[:,:12,1:6]==driver.stand._mit[:,1:6]) and
            np.all(packets[:,12:,3:6]==[0.,5.,60.]),'MIT gains')
    require(np.all(packets.reshape(12,5,16,7)[:,:,:,0:6]==packets[::5,None,:,:6]),'unannounced MIT change')
    at=mt[ids]
    state,jt=_slice(raw,'send_ns',start,60)
    imu,it=_slice(raw,'raw_imu_send_ns',start,26)
    require(np.diff(jt).max()<=4*MS and np.diff(it).max()<=10*MS,'feedback gap')
    j=prior.prior(jt,at,0,6*MS)
    i=prior.prior(it,at,1,16*MS)
    q=raw['q'][state][j][:,order]
    dq=raw['dq'][state][j][:,order]
    obs=raw['raw_imu'][imu][i]
    require(all(np.isfinite(a).all() for a in [q,dq,obs]),'feedback')
    cmd,last=_shaped(raw,start)
    anchors=q[:,12:]+packets[ids,12:,2]/prior.CFG['cutoff_kp']
    require(np.max(np.ptp(anchors,axis=0))<=1e-6,'inconsistent hold anchor')
    return driver.stand,dict(names=names,start_ns=start,mit_ns=int(mt[-1]),fire_ns=int(at[-1]),walking=False,
        mit=packets[-1,:,:6].copy(),anchor=anchors[-1].copy(),fire=at,joint=jt[j],imu=it[i],
        shaped=cmd,cmd_ns=int(last),q=q,dq=dq,omega=obs[:,3:6],down=_gravity(obs),
        previous=packets[ids-1,:,:6],targets=packets[ids,:,:6])


def _replay(stand,p,zero=False):
    stand.reset()
    out=[]
    for j,old in enumerate(p['previous']):
        y=stand.step(p['omega'][j],p['down'][j],p['q'][j,:12],p['dq'][j,:12],
            np.zeros(3) if zero else p['shaped'][j],previous=stand.previous_action(old[:12]))
        out.append(y[:,0])
    return np.array(out)


def reconstruct(raw,args):
    """Use only packets before args['t'][0]. Clock phase and archive identity set by caller."""
    stand,p=_context(raw,args)
    p['predicted']=_replay(stand,p)
    p['history']=stand._history.copy()
    p['action']=stand.previous_action(p['mit'][:12])
    require(np.max(abs(p['action']))<=stand._action_limit and p['history'].shape==(5,45),'actor state')
    return p


def prime(r,p):
    """Install once, before advancing the SR9 clock. Sensor/world initialization is separate."""
    driver=r.actor.driver
    require(not r.targets and r.count==0 and r.ticks[0]==p['start_ns']+PHASE and
            r.fire[0] and not r.walking[0] and p['walking'] is False,'initial clock or mode')
    require(driver.walk.names==p['names'] and r.actor.feed.driver is driver,'runner axes')
    shapes=dict(action=(12,),mit=(16,6),history=(5,45),anchor=(4,))
    require(all(p[k].shape==s and np.isfinite(p[k]).all() for k,s in shapes.items()),'malformed seed')
    require(p['fire_ns']<p['mit_ns']<p['start_ns'] and
            np.array_equal(p['action'],driver.stand.previous_action(p['mit'][:12])),'inconsistent seed')
    driver.walk.reset()
    driver.stand.reset()
    driver.mode=False
    driver.stand._previous=p['action'].copy()
    driver.stand._history=p['history'].copy()
    r.actor.feed.stand.anchor=p['anchor'].copy()
    r.world.previous=p['mit'].copy()
    r.prior_target=r.world.previous
