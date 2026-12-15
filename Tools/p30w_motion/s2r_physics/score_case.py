"""Compare independent native streams using only board-clock interpolation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, json, csv
import p30_pair as p
from p30_pair import np, rmse, NS, MS, WHEEL, LEGS, require
import launch

def gravity(q):
    x,y,z,w=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.stack([2*(x*z-y*w),2*(x*w+y*z),1-2*(x*x+y*y)],axis=1)

def mat_at(ts,values,t):
    return np.array([np.interp(t,ts,a) for a in values.T]).T

def aligned(w,sim):
    t0=w['t0']; o=w['obs']; ts=sim['t_ns']-t0
    imu=o['imu'][1:]; tu=o['imu_ts'][1:]-t0
    q=o['state'][1:,:,:3]; tj=o['state_ts'][1:]-t0
    qs=p.quaternion_at(ts,sim['quat_xyzw'],tu)
    g1,g2=gravity(imu[:,6:]),gravity(qs)
    direction_error=np.degrees(np.arccos(np.clip((g1*g2).sum(axis=1),-1,1)))
    tilt=np.degrees(np.arccos(np.clip(g2[:,2],-1,1)))
    pitch=np.degrees(np.arcsin(np.clip(-g2[:,0],-1,1)))
    roll=np.degrees(np.arctan2(g2[:,1],g2[:,2]))
    # For acceleration and torque only, use the left sample just before a torque jump.
    def interp(k,t):
        v=mat_at(ts,sim[k],t)
        if k in ('tau','acc'):
            right=ts.searchsorted(t); mask=sim['command_change'][right]&(t<ts[right])
            v[mask]=sim[k][right[mask]-1]
        return v
    ref=p.yaw(imu[:,6:]); pred=p.yaw(qs)
    anchor=w['gates'][0,0]-t0
    ref-=np.interp(anchor,tu,ref); pred-=np.interp(anchor,tu,pred)
    return dict(tu=tu+t0,tj=tj+t0,q=q[:,:,0],dq=q[:,:,1],tau=q[:,:,2],
                yaw=ref,acc=imu[:,:3],gyro=imu[:,3:6],sim_yaw=pred,sim_acc=interp('acc',tu),
                sim_gyro=interp('gyro',tu),sim_q=interp('q',tj),sim_dq=interp('dq',tj),
                sim_tau=interp('tau',tj),tilt_deg=tilt,sim_pitch=pitch,sim_roll=roll,
                real_tilt_deg=np.degrees(np.arccos(np.clip(g1[:,2],-1,1))),tilt_diff=direction_error)

def evaluate(a,start,end):
    j=(a['tj']>=start)&(a['tj']<end); u=(a['tu']>=start)&(a['tu']<end)
    require(j.sum()>5 and u.sum()>5,'empty scoring window')
    err={k:(a['sim_'+k]-a[k])[j if k in ('q','dq','tau') else u]
         for k in ('q','dq','tau','acc','gyro','yaw')}
    index={k:rmse(err[k],axis=0).tolist() for k in ['q','dq','tau','acc','gyro']}
    y=err['yaw']
    leg=float(rmse(err['q'][:,LEGS]))
    wheel=float(rmse(err['dq'][:,WHEEL]))
    yaw=float(rmse(y))
    tilt=float(rmse(a['tilt_diff'][u]))
    gz=float(index['gyro'][2])
    max_tilt=float(a['tilt_deg'][u].max())
    return dict(start_ns=int(start),stop_ns=int(end),n_state=int(j.sum()),n_imu=int(u.sum()),
        leg_rad=leg,wheel_rad_s=wheel,yaw_deg=yaw,tilt_deg=tilt,gz_rad_s=gz,
        yaw_real_end_deg=float(a['yaw'][u][-1]),yaw_sim_end_deg=float(a['sim_yaw'][u][-1]),
        yaw_end_error_deg=float(y[-1]),by_axis=index,
        max_tilt_deg=max_tilt,max_tilt_error_deg=float(a['tilt_diff'][u].max()),
        max_real_tilt_deg=float(a['real_tilt_deg'][u].max()),
        rank_loss=yaw/90+tilt/10+leg/.1+wheel+gz)

def read(path): return json.loads(path.read_text())

def grade(path):
    data=read(path/'run.json')
    gs=data['group']
    right_only=data.get('right_only',False)
    w=p.cut(p.load(),gs,right_only=right_only)
    require(data['input']==w['audit'],'wrong input')
    with np.load(path/'trajectory.npz',allow_pickle=False) as sim:
        require(data['clock_hash']==p.sha(sim['t_ns']),'clock drift')
        a=aligned(w,dict(sim))
    gates=w['gates']
    left=int(gates[0,0]); end=int(w['t1'])
    def crossing(y,k):
        ii=np.flatnonzero(y>k)
        return float((a['tu'][ii[0]]-left)/NS) if len(ii) else None
    report=dict(name=path.name,profile=data['parameters'],group=gs,metrics={},
                tilt_above_45_s=crossing(a['tilt_deg'],45),tilt_above_20_s=crossing(a['tilt_deg'],20),
                tilt_error_exceeds_5_s=crossing(a['tilt_diff'],5),
                yaw_error_exceeds_1_s=crossing(np.abs(a['sim_yaw']-a['yaw']),1),
                loss_scope='entire pair including post-fall, not evidence that motion succeeded',
                clock=data['clock_hash'])
    intervals=dict(pair=(left,end),first_500ms=(left,left+500*MS),first_second=(left,left+NS),
                   ccw=gates[0],cw=gates[-1])
    if right_only:
        intervals.pop('ccw')
        intervals['right_and_tail']=intervals.pop('pair')
    for k,(b,z) in intervals.items():report['metrics'][k]=evaluate(a,b,z)
    report['rank']=[int(data['max_tilt_deg']>45),report['metrics']['right_and_tail' if right_only else 'pair']['rank_loss']]
    require(np.all(np.isfinite(report['rank'])),'nonfinite')
    with (path/'metrics.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    return report

def candidate(rows):
    require(len(rows)>0 and all(r['group']==0 for r in rows),'holdout cannot enter fit')
    require(len(set(r['clock'] for r in rows if r['name']!='factory'))==1,'clock mismatch')
    return min(rows,key=lambda r:(r['rank'],r['name']))

def score_all(folder):
    rows=[]
    for f in sorted(folder.glob('*/run.json')):
        r=f.with_name('metrics.json')
        result=read(r) if r.is_file() else grade(f.parent)
        rows.append(result)
    return rows

def main():
    base=p.OUT/'v1'
    rows=score_all(base/'fit')
    require(len(rows)==9,'stage one grid')
    winner=candidate([r for r in rows if r['name']!='factory'])
    print('stage one',winner['profile'],winner['rank'],flush=True)
    m,d,_=winner['profile']
    launch.prepare(base,0,[(m,d,t) for t in range(1,6)])
    rows=score_all(base/'fit')
    require(len(rows)==14,'stage two grid')
    best=candidate(rows)
    ref=candidate([r for r in rows if r['name']!='factory'])
    chosen=['factory',(.7,1.,0),tuple(ref['profile'])]
    chosen=list(dict.fromkeys(chosen))
    card=dict(best_diagnostic=best['name'],best_ref=ref['name'],rank=best['rank'],
              candidate_admitted=not any(row['rank'][0] for row in [best]) and best['metrics']['pair']['yaw_deg']<=1,
              evaluated=chosen,rows=[(row['name'],row['rank']) for row in rows],split='group_0_only')
    with (base/'frozen.json').open('x') as f:json.dump(card,f,indent=2)
    print('freeze',card,flush=True)
    launch.prepare(base,1,chosen)
    score_all(base/'holdout')

if __name__=='__main__': main()
