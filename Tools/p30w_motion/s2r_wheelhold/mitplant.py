"""Lateral board MIT replay. Score after integration on unchanged simulated and board clocks."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from s2r_station.lateral_math import held,compare
from s2r_still.real import table,save,rms
from s2r_prefix.score import old,yaw
from .mitplant_run import (cases,reference,branches,BASE,HERE,SOURCE,sha,require,real,
                           MS,STEP,src,fingerprint,sim,NAMES)
from .mitplant_math import order,event,ARMS,PROBES
from . import mitplant_cross as cross


def score(raw,a,t,x):
    axes=a['names']
    ix=order(raw['joint_names'],axes)
    imu=held(raw['raw_imu_send_ns'],raw['raw_imu'],t,10*MS)
    pos=held(raw['send_ns'],raw['pose'],t,4*MS)[:,ix]
    predicted=np.c_[x[:,10:22],x[:,38:42]]
    quat=x[:,[4,5,6,3]]
    diff=yaw(quat)-yaw(imu[:,6:10])
    tilt=old.inclination(imu[:,6:10],quat)
    return np.c_[predicted-pos,x[:,7:10]-imu[:,3:6],tilt,np.degrees(diff-diff[0])]


def trajectory(raw,a,arm,t,x,on,off,meta,groups,axes):
    time=t[::40];state=x[::40]
    d=score(raw,a,time,state)
    labels=[*a['names'],'gyro_x','gyro_y','gyro_z','tilt','relative_yaw']
    units=['rad']*12+['rad/s']*7+['deg']*2
    end=time[-1]+1
    windows=[('idle',on-500*MS,on),('entry',on,on+300*MS)]
    if arm in ARMS:
        windows.extend([('active',on+300*MS,off),('stop',off,end),('post',on,end)])
    for window,left,right in windows:
        sel=(time>=left)&(time<right)
        e=d[sel]
        require(len(e)>0,'empty window')
        error=np.sqrt((e**2).mean(axis=0))
        worst=[np.argmax(error[u:v])+u for u,v in ((0,12),(12,16),(16,19))]
        groups.append(dict(**meta,window=window,frames=len(e),leg=rms(e[:,:12]),wheel=rms(e[:,12:16]),
            gyro=rms(e[:,16:19]),tilt_deg=rms(e[:,19]),yaw_deg=rms(e[:,20]),
            worst_leg=labels[worst[0]],worst_wheel=labels[worst[1]],worst_gyro=labels[worst[2]],
            max_tilt_deg=max(e[:,19]),min_height_m=min(state[sel,2])))
        for j,(label,unit) in enumerate(zip(labels,units,strict=True)):
            axes.append(dict(**meta,window=window,axis=label,unit=unit,
                rmse=error[j],peak=max(abs(e[:,j])),bias=e[:,j].mean()))
    return d


def edges(raw,a,t,x,on,meta,events):
    # Restrict every arm, including the replay of the original policy, to one common 300 ms window.
    end=on+300*MS
    channels=[]
    for key,real,guess,gap,names in [('send_ns',raw['dq'][:,order(raw['joint_names'],a['names'])],
          x[:,26:],4,a['names']),('raw_imu_send_ns',raw['raw_imu'][:,3:6],x[:,7:10],10,
          ['gyro_x','gyro_y','gyro_z'])]:
        stamps=raw[key]
        sel=(stamps>=on-80*MS)&(stamps<end)
        stamps=stamps[sel]
        pred=held(t,guess,stamps,STEP)
        channels.extend((stamps,real[sel,j],pred[:,j],gap,name) for j,name in enumerate(names))
        if gap==4:
            channels.append((stamps,abs(real[sel,12:]).max(1),abs(pred[:,12:]).max(1),gap,'wheels'))
    for clock,r,p,gap,label in channels:
        for threshold in ([.05,.10,.20] if label=='wheels' else [.05]):
            actual=event(clock,r,on,end,gap,threshold)
            sim=event(clock,p,on,end,gap,threshold)
            lo,hi,err,flag=compare(actual,sim)
            row=dict(**meta,channel=label,threshold=threshold,error_ms=err,
                     low_ms=lo,high_ms=hi,screen4=flag)
            for tag,value,z in [('real',actual,r),('sim',sim,p)]:
                for k in ('status','lo_ms','hi_ms','confirm_ms'):
                    row[tag+'_'+k]=value.get(k)
                row[tag+'_peak']=max(abs(z[clock>=on]))
                row[tag+'_idle_peak']=max(abs(z[clock<on]))
            events.append(row)


def first(t,on,mask):
    at=np.flatnonzero(mask & (t>=on))
    return float((t[at[0]]-on)/MS) if len(at) else None


def audit(name,events,groups):
    current=[r for r in events if r['clip']==name and r['threshold']==.05]
    prev=real.load_rows(BASE/'正式/响应.csv')
    for channel in [*src.NAMES,'wheels']:
        ref,=(r for r in prev if r['clip']==name and r['lead_cutoff_ms']=='2620' and r['channel']==channel)
        new,=(r for r in current if r['channel']==channel and r['arm']=='frozen')
        for old,now in [('real','real'),('same','sim')]:
            if float(ref[old+'_confirm_ms'])<300:
                for k in ['hi_ms','lo_ms','confirm_ms']:
                    require(float(ref[old+'_'+k])==new[now+'_'+k],'onset')
    prior=[r for r in real.load_rows(BASE/'正式/分段.csv') if r['clip']==name and
             r['lead_cutoff_ms']=='2620' and r['window']!='idle']
    for row in prior:
        new,=(g for g in groups if g['clip']==name and g['arm']=='frozen' and g['window']==row['window'])
        for k in ['frames','leg','wheel','gyro','yaw_deg','tilt_deg']:
            require(abs(float(row[k])-new[k])<1e-12,'segment '+k)


def main(folder):
    logs=[];events=[];groups=[];axes=[]
    cross_groups=[];cross_events=[];cross_logs=[]
    for row,r,a,b,gaps,digests in cases():
        name=row['clip'];on=int(row['start_ns']);off=int(row['stop_ns'])
        cross.lock(digests)
        z,state=reference(r,a,b)
        alt=cross.alternate(state,a)
        for arm,x,tau,u,t,same in branches(r,a,row,z,state):
            meta=dict(clip=name,arm=arm)
            require(t[0]==a['t'][0] and t[-1]>=on+300*MS-STEP,'support')
            d=trajectory(r,a,arm,t,x,on,off,meta,groups,axes)
            edges(r,a,t,x,on,meta,events)
            k=t.searchsorted(on)
            near=(t>=on)&(t<on+10*MS)
            entry=(t>=on)&(t<on+300*MS)
            require(np.all(u[entry,12:,4]==5) and not np.any(u[entry,12:,1]),'nonzero wheel target')
            alt_x,alt_tau,dry=cross.controlled(alt,u)
            np.testing.assert_array_equal(alt_x[0],x[0])
            cross.compare_group(meta,a,r,on,t,x,alt_x,dry,cross_events)
            delta=trajectory(r,a,arm,t,alt_x,on,off,meta,cross_groups,[])
            cross_logs.append(dict(**meta,tape=fingerprint(u),state=fingerprint(alt_x),steps=len(alt_x),
                  seed_state=fingerprint(alt_x[0]),friction=fingerprint(dry),torque=fingerprint(alt_tau),
                  peak_friction=max(abs(dry).flatten()),min_height_m=min(alt_x[:,2]),
                  under_0_4m_ms=first(t,on,alt_x[:,2]<.4),tilt_above_3deg_ms=first(t[::40],on,delta[:,19]>3)))
            logs.append(dict(**meta,on=on,off=off,seed=int(b['last_seed_ns']),
                initial=t[0],end=t[-1],steps=len(t),matched_prefix_steps=same,
                first_10ms_q_shift=max(abs(u[near,:12,0]-u[k-1,:12,0]).flatten()),
                wheel_ff_peak=max(abs(u[entry,12:,2]).flatten()),
                applied_wheel_peak=max(abs(tau[entry,12:]).flatten()),
                under_0_4m_ms=first(t,on,x[:,2]<.4),tilt_above_3deg_ms=first(t[::40],on,d[:,19]>3),
                max_tilt_after_deg=max(d[t[::40]>=on,19]),min_height_m=min(x[:,2]),
                seed_state=fingerprint(x[0]),tape=fingerprint(u),state=fingerprint(x),torque=fingerprint(tau),
                published_mit=fingerprint(r['raw_target_send_ns'],r['raw_target']),
                **{key+'_gap_ms':value for key,value in gaps.items()}))
        audit(name,events,groups)
        ix=r['raw_target_send_ns']
        k=ix.searchsorted(on)-1
        wheel_targets=r['raw_target'][k:ix.searchsorted(on+300*MS),3::4,:6]
        require(np.all(wheel_targets==wheel_targets[0]),'static wheel targets')
        for result in (logs,cross_logs):
            by={q['arm']:q for q in result if q['clip']==name}
            for i,j in (('hold','wheel_fx'),('delta','leg_fx')):
                require(all(by[i][f]==by[j][f] for f in ('tape','state','torque')),'negative arm')
        same=[e for e in cross_events if e['clip']==name and e['channel']=='wheels' and e['level']==.05]
        print('candidate',name,[(k['arm'],k['alt_status'],k['alt_ms'],k['alt_rmse']) for k in same
              if k['arm'] in ('frozen','mit','delta','hold')],flush=True)
        print('matched',name,flush=True)
    n=len(NAMES)*(len(ARMS)+len(PROBES))
    require(len(logs)==n and len(events)==n*22 and len(groups)==140 and len(axes)==21*len(groups),'counts')
    for name in NAMES:
        current=[r for r in logs if r['clip']==name]
        require(len({r['seed_state'] for r in current})==1,'different initialization')
    require(len(cross_events)==600 and len(cross_groups)==140 and len(cross_logs)==40,'cross coverage')
    for left,right in zip(logs,cross_logs,strict=True):
        require(all(left[k]==right[k] for k in ('arm','clip','steps','tape','seed_state')),'identical control')
    table(folder/'交叉运行.csv',cross_logs)
    table(folder/'交叉窗口.csv',cross_groups)
    table(folder/'交叉首动.csv',cross_events)
    table(folder/'运行.csv',logs)
    table(folder/'窗口.csv',groups)
    table(folder/'逐轴.csv',axes)
    table(folder/'首动.csv',events)
    save(folder/'凭据.json',dict(device=src.DEVICE,urdf=src.SHA,mujoco=mj.__version__,
        selection=cross.PIN,candidate=cross.MODEL,same_input_trials=len(cross_logs),
        same_input_steps=sum(q['steps'] for q in cross_logs),cross_plan=sha(HERE/'cross.md'),
        source=digests,baseline=SOURCE,plan=sha(HERE/'plan.md'),supplement=sha(HERE/'probe.md'),
        open_loop_runs=len(logs),open_loop_steps=sum(r['steps'] for r in logs),
        full_length_per_clip=list(ARMS),startup_only_per_clip=list(PROBES),
        original_policy_runs=len(NAMES),policy_steps=sum(r['steps'] for r in logs if r['arm']=='frozen'),
        physical_step_ns=STEP,post_initial_state_injections=0,simulation_only=True,independent_validation=False,
        implementation={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('mitplant*.py'))},
        dependencies={k.__name__:sha(Path(k.__file__)) for k in (sim,sim.prior,sim.phase)}))


if __name__=='__main__':main(Path(sys.argv[1]))
