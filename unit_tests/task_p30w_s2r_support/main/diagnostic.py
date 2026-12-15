"""Post-hoc D12 counterfactual. Not a calibration, new acceptance or executable motion policy.
Run from the worktree root with PYTHONPATH=Tools/p30w_motion:Tools and p30-sim2sim python -B.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from s2r_support.plant import source,base,sim,HERE,MS,AXES,real,require
from s2r_support.phase import Feed,prior
from s2r_contact.policy_closed import cycle
from s2r_contact.policy_clock import smooth,full_request
from s2r_contact import policy_clock


def diagnose():
    r,a=source('D12')
    p=base.order(r['joint_names'],AXES)
    data=[x for x in real.load_rows(HERE/'整段/更新.csv') if x['clip']=='D12' and x['imu_us']=='1000']
    def get(k):
        return np.array([int(x[k]) for x in data])
    t=get('tick')
    clock=np.arange(t[0],t[-1]+1,10*MS,dtype=np.int64)
    grid=np.r_[clock[0]-np.arange(300,0,-1)*10*MS,clock]
    raw=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t'])
    base_req=full_request(raw,grid,1450)
    alt_req=full_request(raw,grid,1482)
    require(np.flatnonzero(np.any(base_req[:300]!=alt_req[:300],axis=1)).tolist()==
            [150,168,210,224,270],'prefix sequence')
    seed=sim.prior.inputs('D1',r,a)
    j=r['send_ns'].searchsorted(get('joint'))
    i=r['raw_imu_send_ns'].searchsorted(get('imu'))
    m=r['raw_target_send_ns'].searchsorted(get('previous'))
    old=r['raw_target'][m][:,p,:6]
    actual=r['raw_target'][m+1][:,p,:6]
    g=sim.prior.past._gravity(r['raw_imu'][i])
    for field,stamps in [('joint',r['send_ns'][j]),('imu',r['raw_imu_send_ns'][i]),
                         ('previous',r['raw_target_send_ns'][m]),('paired',r['raw_target_send_ns'][m+1])]:
        np.testing.assert_array_equal(get(field),stamps)
    require(len(t)==2613 and get('strict').all(),'clock')
    variants=[('frozen',False,False),('SE2_prefix',True,False),
              ('two_joint_frames',False,True),('both',True,True)]
    for name,warm,joint in variants:
        req=base_req.copy()
        driver=prior.Driver('zero')
        driver.walk.reset()
        driver.stand.reset()
        driver.mode=False
        local=dict(seed)
        if warm:
            # Of the 32 post-hoc subsets of the five changed pre-start requests, these
            # two are sufficient. Keep the entire post-start SE2 selection frozen.
            req[[150,270]]=alt_req[[150,270]]
        shaped=smooth(req,True)
        walk,fire=cycle(shaped[300:])
        np.testing.assert_array_equal(t,clock[fire])
        np.testing.assert_array_equal(walk[fire],get('walk'))
        if warm:
            local['shaped']=shaped[290:300:2]
            actor=prior.Driver('zero').stand
            sim.prior.past._replay(actor,local)
            local['history']=actor._history.copy()
        driver.stand._previous=local['action'].copy()
        driver.stand._history=local['history'].copy()
        f=Feed(driver,'limited',local['anchor'].copy())
        ids=j.copy()
        if joint:
            ids[[250,2552]]-=1
        require((r['send_ns'][ids]<np.minimum(t,get('paired'))).all(),'future sample')
        cmd=shaped[300:][fire]
        pred=np.array([f.action(int(row['walk']),r['raw_imu'][i[l],3:6],g[l],r['q'][ids[l],p],
                                r['dq'][ids[l],p],cmd[l],old[l]) for l,row in enumerate(data)])
        d=np.abs(pred-actual)
        hit=(d<=[1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]).all(axis=(1,2))
        digest=real.fingerprint(pred)
        if name=='frozen':
            np.testing.assert_array_equal(hit,get('hit'))
            ref,=(x for x in real.load_rows(HERE/'整段/条件.csv') if x['clip']=='D12' and x['imu_us']=='1000')
            require(digest==ref['targets'],'frozen identity')
        print(json.dumps(dict(case=name,n=len(hit),hits=int(hit.sum()),missed=int((~hit).sum()),
                    max_abs=float(d.max()),targets=digest)),flush=True)


if __name__=='__main__':
    with TemporaryDirectory(dir='/tmp') as tmp,patch.object(policy_clock,'WORK',Path(tmp)),\
            patch.object(sim.prior.past,'HERE',Path(tmp)):
        diagnose()
