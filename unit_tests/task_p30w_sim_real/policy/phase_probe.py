"""Post-hoc phase attribution on four old C recordings. Never use for scoring."""
import argparse
import copy
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from turn_driver import Actor, schedule, MS
from policy_input import HASHES
from stand_audit import BASE, load, require, sha, TRIALS

HERE=Path(__file__).resolve().parent
OUT=BASE/'相位诊断'
LAGS=tuple(product(range(3),range(2)))
LIMIT=np.array([1e-6,1e-5])


def sensors(t,tick,depth):
    require(np.all(np.diff(t)>0) and depth>0,'nonincreasing clock or invalid depth')
    latest=t.searchsorted(tick,side='left')-1
    require((latest>=depth-1).all(),'missing candidate history')
    return latest[:,None]-np.arange(depth)


def influence(flags):
    """One changed observation can affect its own output and up to four later outputs."""
    return np.convolve(flags,np.ones(5),'full')[:len(flags)]>0


def phase_bound(x,previous):
    """Optimistic in-sample lower bound on errors of an age-phase cutoff."""
    require(len(x)==len(previous)>0 and previous.dtype==np.bool_,'invalid phase labels')
    # Equal timestamps cannot be separated by a threshold.
    levels,idx=np.unique(x,return_inverse=True)
    p=np.bincount(idx[previous],minlength=len(levels))
    n=np.bincount(idx[~previous],minlength=len(levels))
    wrong=np.r_[n.sum(),n.sum()+np.cumsum(p-n)]
    k=int(wrong.argmin())
    return dict(wrong=int(wrong[k]),last_latest_ns=None if k==0 else int(levels[k-1]),
                first_previous_ns=None if k==len(levels) else int(levels[k]))


def error(mit,target):
    return np.array([np.abs(mit[:12,0]-target[:12,0]).max(),np.abs(mit[12:,1]-target[12:,1]).max()])


def infer(actor,signals,target,previous):
    """Only Actor.step replaces its history; branch copies safely share the immutable ONNX session."""
    costs=[]
    errors=[]
    selected=None
    minimum=np.inf
    actual=actor.previous_action(target)
    for candidate in signals:
        branch=copy.copy(actor)
        mit=branch.step(*candidate,previous=previous)
        d=branch.previous_action(mit)-actual
        cost=float(np.linalg.norm(d))
        errors.append(error(mit,target))
        costs.append(cost)
        if cost<minimum:
            minimum=cost
            selected=branch
    require(np.isfinite(costs).all() and selected is not None,'invalid candidate prediction')
    errors=np.asarray(errors)
    return dict(actor=selected,cost=np.array(costs),best=int(np.argmin(costs)),errors=errors,
                matches=int(((errors<=LIMIT).all(axis=1)).sum()))

def stats(errors):
    return dict(mismatch=int(np.count_nonzero((errors>LIMIT).any(axis=1))),
                max_leg_rad=float(errors[:,0].max()),max_wheel_rad_s=float(errors[:,1].max()))


def case(name):
    w,se,meta,sig=load(name)
    archive=BASE/'仲裁核验/audit.json'
    src=next(r for r in json.loads(archive.read_bytes())['rows'] if r['name']==name)
    require(src['run_uuid']==meta['trial']['run_uuid'] and src['npz_sha256']==sig['se2']
            and sig['native']==src['native_sha256'] and src['execution_status']=='aborted',
            'different source or trial')
    actor=Actor(history_init='zero')
    latest,previous=copy.copy(actor),copy.copy(actor)
    order=np.array([w['joint_names'].tolist().index(n) for n in actor.names])
    t=w['raw_target_send_ns']
    mit=w['raw_target'][:,order,:6]
    changed=1+np.flatnonzero(np.any(np.diff(mit,axis=0)!=0,axis=(1,2)))
    updates,walk,yaw=schedule(t,int(changed[0]),se['send_ns'],se['velocity'])
    require(np.array_equal(updates,changed) and np.array_equal(walk,mit[updates,0,5]==110),
            'policy switch discrepancy')
    ids=updates[walk]
    ticks=t[ids]
    require(len(ids)>0 and np.all(np.diff(ids)==10),'expected one continuous walk segment')
    state,imu=w['send_ns'],w['raw_imu_send_ns']
    joints=sensors(state,ticks,3)
    imus=sensors(imu,ticks,2)
    recv_order=w['raw_target_order'][ids]
    require((w['state_order'][joints]<recv_order[:,None]).all()
            and (w['raw_imu_order'][imus]<recv_order[:,None]).all(),'sensor received after sent target')
    raw=w['raw_imu']
    x,y,z,r=(raw[:,6:]/np.linalg.norm(raw[:,6:],axis=1,keepdims=True)).T
    gravity=np.c_[2*(y*r-x*z),-2*(x*r+y*z),2*(x*x+y*y)-1]
    best=[]
    costs=[]
    all_errors=[]
    counts=[]
    base=[]
    delayed=[]
    for k,(row,speed) in enumerate(zip(ids,yaw[walk])):
        prior=actor.previous_action(mit[row-1]) if k else None
        signals=[]
        for jlag,ilag in LAGS:
            j,g=joints[k,jlag],imus[k,ilag]
            signals.append((raw[g,3:6],gravity[g],w['q'][j,order],w['dq'][j,order],[0.,0.,speed]))
        target=mit[row]
        base.append(error(latest.step(*signals[0],previous=prior),target))
        delayed.append(error(previous.step(*signals[LAGS.index((1,0))],previous=prior),target))
        out=infer(actor,signals,target,prior)
        actor=out['actor']
        best.append(out['best'])
        counts.append(out['matches'])
        costs.append(out['cost'])
        all_errors.append(out['errors'])
    base,delayed,costs,all_errors=map(np.asarray,(base,delayed,costs,all_errors))
    k=np.arange(len(ticks))
    posterior=all_errors[k,best]
    lj,li=np.array(LAGS)[best].T
    joint_latest=state[joints[:,0]]
    imu_latest=imu[imus[:,0]]
    joint_phase=joint_latest%(10*MS)
    age=ticks-joint_latest
    gap=ticks-t[ids-1]
    spread=influence((lj!=0)|(li!=0))
    miss=(base>LIMIT).any(axis=1)
    order_gap=recv_order-w['state_order'][joints[:,0]]
    earlier=lj>0
    switch=(np.flatnonzero(abs(np.diff(ticks)-20*MS)>.5*MS)+1).tolist()
    trace=dict(target_ns=ticks,target_index=ids,joint_latest_ns=joint_latest,imu_latest_ns=imu_latest,
               target_gap_ns=gap,chosen_joint_ns=state[joints[k,lj]],chosen_imu_ns=imu[imus[k,li]],
               order_gap=order_gap,imu_order_gap=recv_order-w['raw_imu_order'][imus[:,0]],
               rx_delta_ns=w['raw_target_mono_ns'][ids]-w['mono_ns'][joints[:,0]],
               age_ns=age,phase_ns=joint_phase,lag_joint=lj,lag_imu=li,affected=spread,
               latest_error=miss,within_count=counts,costs=costs,
               all_errors=all_errors,latest_abs=base,previous_abs=delayed,posterior_abs=posterior,
               yaw=yaw[walk])
    summary=dict(name=name,source=sig,independent_validation=False,execution_status='aborted',
                 scope='post_hoc_only',ticks=len(ids),latest=stats(base),previous=stats(delayed),
                 posterior=stats(posterior),affected=int(spread.sum()),
                 mismatch_outside_or_missing_inside=int(np.count_nonzero(miss!=spread)),
                 ambiguous_or_unmatched=int(np.count_nonzero(np.array(counts)!=1)),
                 lag_counts=[int(best.count(j)) for j in range(len(LAGS))],
                 min_runner_up=float(np.sort(costs,axis=1)[:,1].min()),max_best=float(costs.min(axis=1).max()),
                 sequence_change_index=switch,older_joint_indices=k[earlier].tolist(),
                 old_despite_adjacent_order=int(np.count_nonzero(earlier&(order_gap==1))),
                 naive_age_disagreement=int(np.count_nonzero((age<MS)!=earlier)),
                 after_fit_phase_bound=phase_bound(joint_phase,earlier))
    for label,pick in [('latest_chosen',~earlier),('older_chosen',earlier)]:
        if pick.any():
            summary[label]={key:np.quantile(trace[key][pick],[0,.5,1]).tolist()
                            for key in ('age_ns','phase_ns','order_gap','rx_delta_ns','target_gap_ns')}
    return summary,{key:np.asarray(a) for key,a in trace.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not args.check:
        OUT.mkdir(exist_ok=False)
    phases=[]
    prev=[]
    log=[]
    cases=[]
    for name in TRIALS:
        r,v=case(name)
        phases.append(v['phase_ns'])
        prev.append(v['lag_joint']>0)
        p=OUT/(name+'.npz')
        if not args.check:
            with p.open('xb') as f:
                np.savez_compressed(f,**v)
        with np.load(p,allow_pickle=False) as f:
            require(set(f.files)==set(v) and all(np.array_equal(f[k],x) for k,x in v.items()),
                    'raw diagnostics changed')
        r['trace_sha256']=sha(p)
        for k,stamp in enumerate(v['target_ns']):
            log.append([name,k,stamp,v['lag_joint'][k],v['lag_imu'][k],v['age_ns'][k],v['phase_ns'][k],
                        v['target_gap_ns'][k],v['order_gap'][k],v['imu_order_gap'][k],v['rx_delta_ns'][k],
                        int(v['affected'][k]),int(v['latest_error'][k]),v['within_count'][k],
                        *v['latest_abs'][k],*v['posterior_abs'][k]])
        cases.append(r)
        print(name,r['ticks'],r['lag_counts'],r['latest']['mismatch'],r['posterior']['mismatch'],
              r['mismatch_outside_or_missing_inside'],r['ambiguous_or_unmatched'],r['trace_sha256'])
    csvpath=OUT/'仅后验_逐步相位.csv'
    header=('旧场试次 步序从零 MIT板时_ns 后验关节回退帧数 后验IMU回退帧数 最新关节年龄_ns 最新关节模10ms相位_ns '
            '相邻MIT间隔_ns 最新关节与MIT到达序差 最新IMU与MIT到达序差 主机收包间隔_ns '
            '历史影响区间 固定最新超差 符合数值误差的候选数 固定最新腿最大误差_rad 固定最新轮最大误差_rad_s '
            '后验腿最大误差_rad 后验轮最大误差_rad_s').split()
    if not args.check:
        with csvpath.open('x',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows([header,*log])
    with csvpath.open(encoding='utf-8-sig',newline='') as f:
        require(list(csv.reader(f))==[list(map(str,row)) for row in [header,*log]],'table changed')
    report=dict(scope='development_only_uses_current_MIT_for_label_selection',
                independent_validation=False,predictive_score=False,
                policy_sha256=HASHES['policy.onnx'],policy_config_sha256=HASHES['policy.yaml'],
                code_sha256={p.name:sha(p) for p in [Path(__file__),HERE/'stand_audit.py',
                             HERE/'turn_driver.py',HERE.parent/'interactive/policy_input.py']},
                after_fit_phase_bound=phase_bound(np.concatenate(phases),np.concatenate(prev)),
                tested_lags_joint_imu=[list(r) for r in LAGS],limits_leg_wheel=LIMIT.tolist(),
                table_sha256=sha(csvpath),trials=cases)
    path=OUT/'index.json'
    if not args.check:
        with path.open('x') as f:
            json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n')
    require(report==json.loads(path.read_text()),'report changed')


if __name__=='__main__':
    main()
