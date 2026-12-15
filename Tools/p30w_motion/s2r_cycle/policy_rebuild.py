"""Offline conditional MIT command reconstruction, P30W-C0-HW0D3, one archived session."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
BENCH=ROOT/'unit_tests/task_p30w_sim_real'
sys.path.insert(0,str(ROOT/'Tools/p30w_motion'))
sys.path.insert(0,str(BENCH/'policy'))
from turn_driver import Driver, CFG, SCALE, JERK, ACC, MS
from policy_input import HASHES, ort

RAW='3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prior(t,query,skip,age):
    """Select a strictly earlier sample on the common board clock."""
    require(skip>=0 and np.all(np.diff(t)>0),'clock regression')
    i=np.searchsorted(t,query)-1-skip
    require(np.all(i>=0) and np.all(query-t[i]<=age),'insufficient history or stale')
    return i


def profile(request):
    """Causal 1-D jerk-limited velocity transitions sampled every 10 ms.

    Pure yaw only, zero initial speed and acceleration. Use the analytic
    two-phase solution when peak acceleration stays below the configured cap.
    """
    require(np.isfinite(request).all() and np.max(np.abs(request))<=1,'bad yaw')
    out=[]
    v=a=0.
    for u in request:
        dest=float(u)*SCALE
        sign=1. if dest-v>=a*abs(a)/(2*JERK) else -1.
        peak=np.sqrt(max(0.,a*a/2+sign*JERK*(dest-v)))
        require(peak<=ACC,'requires acceleration-limited plateau')
        t1=max(0.,(peak-sign*a)/JERK)
        t2=peak/JERK
        if t1+t2<=.01:
            v,a=dest,0.
        else:
            first=min(t1,.01)
            for dt,j in ((first,sign*JERK),(.01-first,-sign*JERK)):
                v+=a*dt+j*dt*dt/2
                a+=j*dt
        out.append(v)
    return np.asarray(out)


def ticks(y):
    heart=y[:,:,6]
    require(np.isfinite(y).all() and np.all(heart==heart[:,:1]) and
            np.all(np.diff(heart[:,0])%200==1),'MIT dropped heartbeat')
    ids=np.flatnonzero(np.any(np.diff(y[:,:,:2],axis=0),axis=(1,2)))+1
    require(len(ids)>1 and np.all(np.isin(np.diff(ids),[5,10])),'irregular MIT schedule')
    return ids


def active(mit):
    return np.c_[mit[:,:12,0],mit[:,12:,1]]


def clip(raw,index):
    start,end=raw['turn_command_board_ns'][2*index:2*index+2].reshape(-1)[[0,3]]
    left,right=start-200*MS,end+1500*MS
    t=raw['target_board_ns']
    a,b=t.searchsorted([left,right])
    for key,limit in [('target',4),('state',4),('imu',10),('cmd',50)]:
        stamps=raw[key+'_board_ns']
        gap=np.diff(stamps[stamps.searchsorted(left)-1:stamps.searchsorted(right)+1])
        require(gap.min()>0 and gap.max()<=limit*MS,'bad clock '+key)
    target=raw['target']
    ids=ticks(target[a:b])+a
    event=t[ids]
    steps=np.arange(ids[0],ids[-1]+1,5)
    at=(ids-ids[0])//5
    cmd=raw['cmd'][prior(raw['cmd_board_ns'],t[steps],0,50*MS)]
    require((cmd[:,:2]==0).all() and not cmd[0,2],'expected pure yaw')
    walk=target[ids,3,4]==3
    require(np.all(target[ids,3::4,4]==np.where(walk[:,None],3.,5.)) and
            np.sum(np.diff(walk))==4 and not walk[0],'unexpected MIT modes')
    order=np.array([list(raw['joint_names']).index(n) for n in Driver().walk.names])
    return dict(ids=ids,t=event,steps=t[steps],at=at,walk=walk,u=cmd[:,2],order=order,
                actual=target[ids][:,order,:6],previous=target[ids-1][:,order,:6],start=start,end=end)


def inputs(raw,case,params):
    tx=raw['state_board_ns']
    tg=raw['imu_board_ns']
    event=case['t']
    j=prior(tx,event,params['state_skip'],6*MS)
    k=prior(tg,event,params['imu_skip'],16*MS)
    x=raw['state'][j][:,case['order']]
    imu=raw['imu'][k]
    q=imu[:,6:10]
    norm=np.linalg.norm(q,axis=1,keepdims=True)
    require(np.all(abs(norm-1.)<.02),'bad quaternion')
    a,b,c,d=(q/norm).T
    down=-np.stack([2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)],axis=-1)
    return x,imu[:,3:6],down,event-tx[j],event-tg[k]


def infer(raw,case,params,teacher=True):
    drive=profile(case['u'])
    y=drive[np.maximum(0,case['at']-params['cmd_skip'])]
    d=Driver('zero')
    state,gyro,down,dx,dg=inputs(raw,case,params)
    p=[]
    for k,x in enumerate(state):
        previous=case['previous'][k] if teacher or case['t'][k]<case['start'] else None
        p.append(d.step(case['walk'][k],gyro[k],down[k],x[:,0],x[:,1],y[k],previous))
    return np.asarray(p),y,dx,dg


def score(residual):
    require(residual.shape[1:]==(16,) and np.isfinite(residual).all() and len(residual),'invalid error')
    axis=np.sqrt(np.mean(residual**2,axis=0))
    hits=(abs(residual[:,:12]).max(1)<=1e-6)&(abs(residual[:,12:]).max(1)<=1e-5)
    return dict(n=len(hits),hits=int(hits.sum()),per_axis=axis.tolist(),
                leg_rad=float(np.sqrt(np.mean(axis[:12]**2))),
                wheel_rad_s=float(np.sqrt(np.mean(axis[12:]**2))))


def freeze(raw):
    c=clip(raw,0)
    rows=[]
    for ds in (0,1):
        for dg in (0,1,2):
            for du in (0,1,2):
                params=dict(state_skip=ds,imu_skip=dg,cmd_skip=du)
                p,*_=infer(raw,c,params)
                err=active(p-c['actual'])[c['t']>=c['start']]
                rows.append(dict(params=params,**score(err)))
    selected=max(rows,key=lambda r:(r['hits'],-r['wheel_rad_s']))
    return dict(first_only=True,selection='max all-axis hits, tie by wheel RMSE',
                selected=selected['params'],trials=rows)


def archived_loop(folder,name,c):
    """Rerun prior baseline from SE2 alone. Assert identical plant state before scoring MIT."""
    from s2r.native import world,record,drive_filter
    source=folder/'转向模型'/(name+'.npz')
    archive=folder/'原厂策略闭环'/(name+'_1.300_0.20.npz')
    with np.load(source,allow_pickle=False) as src, np.load(archive,allow_pickle=False) as ref:
        w=world()
        stamps=src['board']
        require(np.array_equal(stamps,ref['board']),'old timeline changed')
        rows=[]
        for k,yaw in enumerate(drive_filter(src['command'],1.3,.2)):
            require(np.allclose(record(w),ref['sim'][k],rtol=0,atol=1e-9),'closed-loop state mismatch')
            w.step([0.,0.,yaw])
            rows.append(w.previous.copy())
    # Zero-order hold. Do not optimize a post hoc phase shift.
    j=prior(stamps,c['t'],0,21*MS)
    return np.asarray(rows)[j],c['t']-stamps[j],{str(path):sha(path) for path in (source,archive)}


def evaluate(raw,index,params,out):
    c=clip(raw,index)
    name=('first','second')[index]
    p,y,dx,dg=infer(raw,c,params)
    rec=infer(raw,c,params,False)[0]
    latest=infer(raw,c,dict(params,imu_skip=0))[0]
    sim,age,files=archived_loop(out.parents[2],name,c)
    t=c['t']
    valid=t>=c['start']
    full=c['walk']&(np.abs(y)==SCALE)
    # Keep deltas due to stand cutoff wheel effort visible, separately from active targets.
    actual=c['actual']
    diff=p-actual
    masks=dict(all=valid,stand=valid&~c['walk'],walk=valid&c['walk'],
               transient=valid&c['walk']&~full,ccw=valid&full&(y>0),cw=valid&full&(y<0))
    result={}
    for method,mit in [('teacher',p),('latest_imu',latest),('recurrent',rec),('closed_loop',sim)]:
        result[method]={key:score(active(mit-actual)[mask]) for key,mask in masks.items()}
    switch=np.flatnonzero(np.diff(c['walk']))+1
    boundaries=raw['turn_command_board_ns'][index*2:index*2+2].reshape(-1)
    mode=profile(c['u'])**2>CFG['cutoff_value']
    inferred=c['steps'][np.flatnonzero(np.diff(mode))+1]
    dt=np.diff(t)/MS
    names=raw['joint_names'][c['order']]
    result.update(modeled_edge_ms=((inferred-boundaries)/MS).tolist() if len(inferred)==4 else None,
                  observed_edge_ms=((t[switch]-boundaries)/MS).tolist(),
                  switch_period_ms=dt[switch-1].tolist(),period_ms=np.quantile(dt,[0,.5,1]).tolist(),
                  state_age_ms=np.quantile(dx/MS,[0,.5,1]).tolist(),imu_age_ms=np.quantile(dg/MS,[0,.5,1]).tolist(),
                  effort_mismatch_points=int(np.any(diff[valid,:,2]!=0,axis=1).sum()),
                  effort_error_peak_nm=float(abs(diff[valid,:,2]).max()),
                  gain_mismatch_points=int(np.any(diff[valid,:,3:]!=0,axis=(1,2)).sum()),
                  source_files=files,order=names.tolist())
    values=dict(t_ns=t,start_ns=c['start'],end_ns=c['end'],valid=valid,mode_walk=c['walk'],
                full=full,filtered_yaw=y,axis_names=names,actual=actual,teacher=p,latest_imu=latest,
                recurrent=rec,closed_loop=sim,closed_loop_age_ns=age,state_age_ns=dx,imu_age_ns=dg)
    artifact=out/(name+'.npz')
    with artifact.open('xb') as f:
        np.savez_compressed(f,**values)
    with np.load(artifact,allow_pickle=False) as check:
        require(all(np.array_equal(check[k],v) for k,v in values.items()),'NPZ readback')
    result['sha256']=sha(artifact)
    return result


def write(path,doc):
    with path.open('x') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    require(json.loads(path.read_text())==doc,'JSON readback')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--frozen',help='SHA-256 of the first-only frozen selection')
    args=parser.parse_args()
    require(sha(args.input)==RAW,'unexpected primary data')
    with np.load(args.input,allow_pickle=False) as z:
        raw=dict(z)
    out=args.out
    lock=out/'frozen.json'
    source=dict(primary=str(args.input),sha256=RAW,models=HASHES,ort=ort.__version__,numpy=np.__version__,
                scripts={p.name:sha(p) for p in [Path(__file__),BENCH/'policy/turn_driver.py',
                                                BENCH/'interactive/policy_input.py',BENCH/'interactive/policy_live.py',
                                                ROOT/'Tools/p30w_motion/s2r/native.py',ROOT/'Tools/p30w_motion/s2r/__init__.py']})
    if args.frozen is None:
        frozen=dict(source=source,**freeze(raw))
        out.mkdir(parents=True,exist_ok=False)
        write(lock,frozen)
        print(frozen['selected'],sha(lock))
        return
    require(sha(lock)==args.frozen,'selection hash')
    frozen=json.loads(lock.read_text())
    require(frozen==dict(source=source,**freeze(raw)),'selection reproduction')
    pair={}
    for i,name in enumerate(('first','second')):
        r=evaluate(raw,i,frozen['selected'],out)
        pair[name]=r
        print(name,r['observed_edge_ms'],r['modeled_edge_ms'])
        for method in ('teacher','latest_imu','recurrent','closed_loop'):
            s=r[method]['all']
            print(method,s['n'],s['hits'],s['leg_rad'],s['wheel_rad_s'],s['per_axis'][12:])
    table=out/'axis.csv'
    with table.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['group','method','phase','n','all_axis_hits','leg_rad','wheel_rad_s',*pair['first']['order']])
        for name,r in pair.items():
            for method in ('teacher','latest_imu','recurrent','closed_loop'):
                for phase,s in r[method].items():
                    writer.writerow([name,method,phase,s['n'],s['hits'],s['leg_rad'],s['wheel_rad_s'],*s['per_axis']])
    write(out/'scores.json',dict(scope='same session, diagnostic only',independent_validation=False,
          conditional='teacher/latest_imu use observed state, mode, event clock, previous MIT. recurrent uses real state and observed mode, clock, warmup MIT only.',
          closed_loop='native 1.30 x 0.20 s MuJoCo, SE2 only, previous sample hold evaluated at real MIT changes',
          unit='legs position rad, wheels velocity rad/s. Hits require all 12 within 1e-6 and all 4 within 1e-5. Effort and gain separately.',
          frozen_sha256=args.frozen,table_sha256=sha(table),pairs=pair))


if __name__=='__main__':
    main()
