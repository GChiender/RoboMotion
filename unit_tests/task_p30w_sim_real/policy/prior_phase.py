"""Select one state lag per historical pulse on an earlier stationary interval."""
import argparse
import csv
from pathlib import Path
import numpy as np

from turn_driver import Actor, MS
from turn_cases import (CASES, OUT, HERE, ARCHIVE, gravity, check_heart, check_imu,
                        dyn, sha, read, require, audit, load_case, predict, score_mit, native, SOURCE)
from study import write


def pick(errors):
    errors=np.asarray(errors)
    require(errors.ndim==3 and errors.shape[0]==2 and errors.shape[2]==12
            and np.isfinite(errors).all(),'expected two finite leg residual tables')
    hits=(abs(errors).max(axis=2)<=1.e-6).sum(axis=1)
    n=errors.shape[1]
    winners=np.flatnonzero(2*hits>n)
    return dict(n=n,counts=hits.tolist(),lag=int(winners[0]) if n>=10 and len(winners)==1 else None)


def stationary(t,u,before):
    check_heart(u[:,:,6])
    require(len(t)>2 and t[-1]<before and np.all(np.diff(t)>0) and np.max(np.diff(t))<=4*MS,
            'prefix overlap or gap')
    require(np.all(u[:,:,3:6]==np.tile([[80,9,150]]*3+[[0,5,60]],(4,1)))
            and not np.any(u[:,3::4,:3]) and not np.any(u[:,:,1:3]),'not pure stand')
    changes=np.flatnonzero((np.diff(u[:,:,:6],axis=0)!=0).any((1,2)))+1
    require(len(changes)>0 and np.all(np.diff(changes)==10),'irregular stationary ticks')
    return changes


def choose(name):
    folder=OUT/'前置静立'
    path=folder/(name+'.npz')
    with np.load(path,allow_pickle=False) as data:
        w=dict(data)
    ref=read(ARCHIVE/'curves'/(name+'-ref_j.json'))
    before=ref['window']['t0_ns']
    t,st,gt=[w[p+'send_ns'] for p in ('raw_target_','','raw_imu_')]
    require(all(x[-1]<before for x in (st,gt,t)) and np.array_equal(w['joint_names'],dyn.JOINTS)
            and np.array_equal(w['target_fields'],dyn.TARGET_FIELDS)
            and np.array_equal(w['imu_fields'],dyn.IMU_FIELDS),'prefix schema or clock')
    start=int(t[-1])-500*MS
    require(not audit(w,start,t[-1])['issues'],'prefix gap')
    check_imu(gt[gt>=start],w['raw_imu'][gt>=start])
    lo=t.searchsorted(start)
    u=w['raw_target']
    ids=stationary(t[lo:],u[lo:],before)+lo
    actor=Actor(stand=True,history_init='zero')
    order=np.array([dyn.JOINTS.index(n) for n in actor.names])
    errors=[]
    for lag in (0,1):
        actor.reset()
        residuals=[]
        for i in ids:
            j=st.searchsorted(t[i])-1-lag
            g=gt.searchsorted(t[i])-1
            require(j>=0 and g>=0 and t[i]-st[j]<=6*MS and t[i]-gt[g]<=10*MS and
                    max(w['state_order'][j],w['raw_imu_order'][g])<w['raw_target_order'][i],'stale input')
            imu=w['raw_imu'][g]
            prior=actor.previous_action(u[i-1,order,:6])
            expected=actor.step(imu[3:6],gravity(imu[6:]),w['q'][j,order],w['dq'][j,order],[0,0,0],previous=prior)
            residuals.append(expected[:,0]-u[i,order,0])
        errors.append(residuals[4:])
    return dict(**pick(errors),start_ns=start,last_ns=int(t[-1]),t0_ns=before,prefix_sha256=sha(path))


def freeze(path):
    require(not path.exists(),'output exists')
    rows={n:choose(n) for n in CASES}
    path.mkdir(parents=True)
    dest=path/'selection.json'
    write(dest,dict(code=sha(Path(__file__)),rows=rows))
    for n,r in rows.items():
        print(n,r['n'],r['counts'],r['lag'])
    print(sha(dest))


def shifted(c,lag):
    if lag==0:
        return c
    _,w=native(SOURCE,c['name'])
    t=w['send_ns']
    j=t.searchsorted(c['ticks'])-1-lag
    require(not np.any(j<0) and np.all(c['ticks']-t[j]<=6*MS) and
            np.all(w['state_order'][j]<w['raw_target_order'][c['ids']]),'invalid prior state')
    return dict(c,q=w['q'][j][:,c['order']],dq=w['dq'][j][:,c['order']],state_time=t[j])


def check(path,trusted):
    file=path/'selection.json'
    require(sha(file)==trusted,'selection changed')
    doc=read(file)
    require(doc['code']==sha(Path(__file__)),'code changed')
    rows=[]
    evidence={}
    for name in CASES:
        prior=doc['rows'][name]
        require(prior==choose(name),'prefix selection changed')
        c=load_case(name)
        require(prior['t0_ns']==c['t0'] and prior['last_ns']<c['t0'],'prefix overlaps')
        n=int(c['ticks'].searchsorted(c['end'],'right'))-c['warm']
        evidence[name]={}
        for label,lag in [('固定最新',0),('静立选择',prior['lag'])]:
            if lag is None:
                rows.append([name,label,'未确认'])
                continue
            q=shifted(c,lag)
            for kind in ('one','recurrent'):
                score=score_mit(q,predict(q,kind)[:n])
                evidence[name][label+'_'+kind]=score
                r=score['all']
                rows.append([name,label,lag,kind,n,r['within_numerical'],r['leg_rmse_rad'],r['wheel_rmse_rad_s']])
    with (path/'静立相位外推.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('试次 规则 回退包数 推理方式 帧数 数值一致帧数 腿指令RMSE_rad 轮指令RMSE_rad_s'.split())
        writer.writerows(rows)
    write(path/'scores.json',dict(selection_sha256=trusted,scope='development_only',rows=evidence))
    for row in rows:
        print(*row)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--assess')
    args=parser.parse_args()
    if args.assess:
        check(args.path,args.assess)
    else:
        freeze(args.path)
