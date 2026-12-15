"""Separate motion authority, targets, feedback and subthreshold travel on rear alerts."""
from pathlib import Path
import sys
import json
import numpy as np
from s2r_sweep.clock_review import table
from s2r_scenecam.rating import stop_index
from s2r_recovery import stop_hold
from s2r_earlystop.coast_data import reconstruct
from s2r_coast.proof import clock_check
from . import settle_math as calc
from .settle_run import OLD,g,require,read,files,sha,digest,inputs,PINS

FOCUS=('W106','W116','W125')
STUDY=(*FOCUS,'W104','W107','W127')


def dump(p,doc):
    with p.open('x',encoding='utf-8') as f:
        json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda n:n.item())
        f.write('\n')


def bind(site,row,clear):
    paths=files(row)
    base=OLD/clear['source']
    require(base==OLD/'空场'/paths['trace'].relative_to(OLD/'后向') and
            sha(base)==clear['trace'] and row['device']=='0','empty reference')
    doc=json.loads(paths['log'].read_text())
    t=int(row['seen_ms'])
    i=t//20;b=int(row['restart_ms'])//20
    require([r for r in doc['restarts'] if r[0]==t]==[[t,20*b,int(row['clear_ms'])]],'restart')
    with np.load(paths['trace']) as z,np.load(base) as y:
        plant=z['plant'][:b]
        obs=z['observations']
        req=z['requested'][:b]
        cmd=z['command']
        mit=z['mit'][:b]
        axis=z['axis'].tolist()
        force=z['forces'][160:160+b]
        torque=z['torques'][:b]
        for key,arr in (('plant',plant),('mit',mit),('command',cmd),('requested',req)):
            np.testing.assert_array_equal(arr[:i],y[key][:i])
        require(z['columns'][17]=='permitted' and z['columns'][14]=='rear','fields')
        require(axis[12:]==[a+'_foot_joint' for a in ('FL','FR','RL','RR')],'wheel order')
    with np.load(paths['peaks']) as h:
        clock=h['clock'][160:]
        peak=h['peak_xy'][160:]
        spin=h['peak_spin'][160:]
        mu=h['mu'][160:160+b];zone=h['x'][160:160+b]
    with np.load(paths['monitor']) as m:flag=m['anchors'][80:,1].astype(bool)
    with np.load(paths['raw']) as z:leg,gz,n=(z[v][160:] for v in ('leg','gz','n'))
    with np.load(paths['async_sha']) as z:
        np.testing.assert_array_equal(z['gyro'][159:-1,4],gz)
        index=np.flatnonzero(obs[:,14]==1)[0]
        capture=z['capture'][int(obs[index,15])]
    require(index*20==int(row['paired_ms']) and capture[4]==0 and capture[5]==1 and
            capture[2]//1_000_000==int(row['exposure_ms']) and
            t-20<float(row['tip_ms'])<=t and obs[i,12]==1,'rear warning')
    clock_check(clock,obs,flag,cmd)
    active=(peak>calc.XY)|(spin>calc.SPIN)
    a,x,s=calc.window(peak,spin,i,b)
    c=a+10
    k=i+np.flatnonzero(abs(cmd[i:b]).max(axis=1)<=1e-10)[0]
    require(stop_index(obs[:,0],active,t)==a and (a-i)*20==int(row['quiet_ms'])
            and (k-i)*20==int(row['cmd_zero_ms']),'prior clocks')
    other=(active[i-1] and obs[i-1,17] and obs[i,11] and not obs[i,13] and
           not obs[i:b,17].any() and not req[i:b].any() and not cmd[k:b].any() and
           c<=b and i<=k<b and b*20-int(row['clear_ms'])>=2500 and (b-i)*20<8000 and
           obs[b:,17].any() and cmd[b:].any())
    require(other and int(not (x or s))==int(row['continuity']) and row['comparison']=='1'
            and row['rear_check']==row['continuity'] and float(row['closest_mm'])>0,'original verdict')
    require((site in FOCUS)==bool(x or s),'preselected failures')
    require(np.all(obs[i:b,1]==obs[i,1]) and k<a,'one segment')
    task=int(obs[i,1])
    station,goal,heading,inspection=doc['tasks'][task]
    zero=abs(cmd).max(axis=1)<=1e-10
    restored,chosen=reconstruct(leg,gz,zero,flag,'split')
    np.testing.assert_allclose(restored[:b],mit[:,:12,0],rtol=0,atol=1.e-12)
    if k in chosen:require(chosen[k]==n[k],'hip transition')
    # Reconstruct upstream clipping and anticipatory hold on the original delivered clock.
    controller=stop_hold.controller()('ramp')
    for j in range(k-6,b):
        controller.observe(*obs[j,2:5],goal,heading)
        if j<k:expected=mit[j]
        else:
            expected=mit[j].copy()
            expected[12:]=np.tile([0.,0.,0.,0.,8. if j==k else 12.,60.],(4,1))
        result=controller.apply(cmd[j],clock[j,1:5],clock[j,5:9],expected)
        np.testing.assert_array_equal(result,mit[j])
    require(not controller.drift and not controller.spin and controller.window is None and
            flag[k:b].all() and not mit[k:b,12:,:4].any(),'wheel hold')
    return dict(i=i,k=k,a=a,c=c,b=b,task=task,station=station,goal=goal,heading=heading,
       plant=plant,obs=obs[:b],req=req,cmd=cmd[:b],mit=mit,axis=axis,force=force,torque=torque,
       peak=peak[:b],spin=spin[:b],clock=clock[:b],mu=mu,zone=zone,raw=leg[:b],gz=gz[:b],
       mix=chosen.get(k,0),x=x,s=s,base=clear['trace'])


def environment(row,scene,v,data):
    site=row['site']
    i,k,a,c,b=(v[key] for key in ('i','k','a','c','b'))
    body=v['plant'];cmd=v['cmd'];obs=v['obs'];mit=v['mit'];leg=mit[:,:12,0]
    w=mit[k:b,12:]
    terrain=v['mu'][a:b]
    full=data['native']
    require(len(full)==(b-a)*40+1,'sample span')
    np.testing.assert_array_equal(full[::40],body[a-1:b,:13])
    np.testing.assert_array_equal(full[400:],data['replay'])
    stats=calc.sampled(full)
    require(stats['xy_active_bins']==len(v['x']) and stats['spin_active_bins']==len(v['s']),'peaks')
    seen=calc.sampled(full[400:])
    peak=int(np.hypot(full[1:,7],full[1:,8]).argmax()+1)
    crossing=np.hypot(full[1:,7],full[1:,8])>calc.XY
    drift=1000*np.linalg.norm(obs[k:b,2:4]-obs[k,2:4],axis=1).max()
    task_x,task_y=v['goal']
    summary=dict(site=site,label=scene['name'],family=scene['family'],provider=row['provider'],
      continuity=int(row['continuity']),qualified=int(row['qualified']),unknown=int(row['unknown']),
      mission_ok=int(row['mission_ok']),restarts=int(row['restarts']),step=v['task']+1,station=v['station']+1,
      goal_x=task_x,goal_y=task_y,goal_yaw_deg=np.degrees(v['heading']),seen_ms=i*20,
      zero_ms=k*20,quiet_ms=a*20,confirmed_ms=c*20,restart_ms=b*20,
      x_m=body[a-1,0],y_m=body[a-1,1],yaw_deg=np.degrees(obs[a,4]),gradient_deg=-2.25,
      entry_vx=cmd[i-1,0],entry_vy=cmd[i-1,1],entry_wz=cmd[i-1,2],
      drive_authorized_bins=int(obs[i:b,17].sum()),requested_peak=abs(v['req'][i:b]).max(),
      command_peak_after_zero=abs(cmd[k:b]).max(),wheel_target_peak=abs(w[:,:,1]).max(),
      wheel_ff_peak=abs(w[:,:,2]).max(),wheel_kp_peak=w[:,:,3].max(),wheel_kd_start=w[0,0,4],
      wheel_kd_stand=w[-1,0,4],wheel_at_zero_rad=abs(v['clock'][k,1:5]).max(),
      max_sensor_drift_from_zero_mm=drift,gyro_at_zero=v['gz'][k],hip_blend_bins=v['mix'],
      hip_raw_jump=abs(v['raw'][k,:4]-v['raw'][k-1,:4]).max(),
      hip_emitted_jump=abs(leg[k,:4]-leg[k-1,:4]).max(),
      late_leg_changed_ticks=(np.diff(leg[c-1:b],axis=0)!=0).any(1).sum(),
      late_max_leg_update_rad=abs(np.diff(leg[c-1:b],axis=0)).max(),
      late_max_leg_excursion_rad=abs(leg[c:b]-leg[c-1]).max(),
      late_wheel_feedback_rad_s=abs(body[c:b,-4:]).max(),late_peak_wheel_torque_nm=v['torque'][c:b,0].max(),
      peak_vx_mm_s=full[peak,7]*1000,peak_vy_mm_s=full[peak,8]*1000,**stats,
      confirmed_net_mm=seen['net_mm'],confirmed_peak_mm_s=seen['peak_mm_s'],
      confirmed_path_mm=seen['distance_mm'],confirmed_dx_mm=seen['dx_mm'],confirmed_dy_mm=seen['dy_mm'],
      confirmed_excursion_mm=seen['excursion_mm'],above_dx_mm=np.diff(full[:,0])[crossing].sum()*1000,
      above_dy_mm=np.diff(full[:,1])[crossing].sum()*1000,below_path_mm=np.linalg.norm(
      np.diff(full[:,:2],axis=0)[~crossing],axis=1).sum()*1000,
      max_20ms_chord_mm_s=np.linalg.norm(np.diff(full[::40,:2],axis=0),axis=1).max()*50000,
      prefix_sha=digest(body,cmd,mit),stop_sha=digest(full,cmd[a:b],mit[a:b]),source=row['source'],
      trace_sha=row['trace'],peaks_sha=row['peaks'],base_sha=v['base'])
    for j,name in enumerate(g.grade.NAMES):
        summary.update({f'mu_{name}':terrain[0,j],f'changes_{name}':int((np.diff(terrain[:,j])!=0).sum()),
            f'force_{name}_n':v['force'][c:b,j].mean(),f'x_{name}_m':v['zone'][a,j]})
    return summary


def detail(v,site):
    i,k,a,c,b=(v[key] for key in ('i','k','a','c','b'))
    body=v['plant'];mit=v['mit'];leg=mit[:,:12,0]
    for n in range(i-1,b):
        change=leg[n]-leg[n-1]
        j=abs(change).argmax()
        yield dict(site=site,start_ms=n*20,stop_ms=(n+1)*20,from_confirm_ms=(n-c)*20,
            permission=v['obs'][n,17],request=abs(v['req'][n]).max(),vx=v['cmd'][n,0],vy=v['cmd'][n,1],
            wz=v['cmd'][n,2],xy_peak_mm_s=v['peak'][n]*1000,spin_rad_s=v['spin'][n],
            end_speed_mm_s=1000*np.hypot(*body[n,7:9]),dx_mm=(body[n,0]-body[c-1,0])*1000,
            dy_mm=(body[n,1]-body[c-1,1])*1000,largest_change_axis=v['axis'][j],
            leg_delta_rad=change[j],leg_l2_rad=np.linalg.norm(change),
            wheel_target_max_rad_s=abs(mit[n,12:,1]).max(),wheel_ff_max_nm=abs(mit[n,12:,2]).max(),
            wheel_velocity_max_rad_s=abs(body[n,-4:]).max(),wheel_effort_max_nm=v['torque'][n,0],
            wheel_kp_max=mit[n,12:,3].max(),wheel_kd=mit[n,12,4],
            left_n=v['force'][n,:2].sum(),right_n=v['force'][n,2:].sum())


def compare(row,data):
    ref=data['replay']
    for arm in calc.ARMS:
        trial=data[arm]
        require(trial.shape==ref.shape and np.array_equal(trial[0],ref[0]),'fork boundary')
        moved=calc.sampled(trial)
        yield dict(site=row['site'],arm=arm,confirmed_ms=row['confirmed_ms'],restart_ms=row['restart_ms'],
            **moved,peak_shift_mm_s=moved['peak_mm_s']-row['confirmed_peak_mm_s'],
            net_shift_mm=moved['net_mm']-row['confirmed_net_mm'],
            end_delta_mm=np.linalg.norm(trial[-1,:2]-ref[-1,:2])*1000,
            max_delta_mm=np.linalg.norm(trial[:,:2]-ref[:,:2],axis=1).max()*1000,
            same_trajectory=int(np.array_equal(trial,ref)),substeps=len(trial)-1,state_sha=digest(trial))


def bursts(site,a,full):
    for j,(start,end) in enumerate(calc.intervals(np.hypot(full[1:,7],full[1:,8])>calc.XY),1):
        xy=full[start:end+1,:2]
        yield dict(site=site,burst=j,start_ms=20*a+start*.5,end_ms=20*a+end*.5,
               first_sample_ms=20*a+(start+1)*.5,duration_ms=(end-start)*.5,**calc.path(xy))


def run(tmp,dest):
    maps,rear=inputs();base=read('核验/空场.csv')
    env=[];ticks=[];slices=[];checks=[]
    for site,row in sorted(rear.items()):
        v=bind(site,row,base[site])
        with np.load(tmp/(site+'.npz')) as z:data=dict(z)
        record=environment(row,maps[site],v,data)
        env.append(record)
        checks.extend(compare(record,data))
        slices.extend(bursts(site,v['a'],data['native']))
        if site in STUDY:ticks.extend(detail(v,site))
    for row in env:
        row['same_prefix']=' '.join(s['site'] for s in env if s['prefix_sha']==row['prefix_sha'])
        row['same_stop']=' '.join(s['site'] for s in env if s['stop_sha']==row['stop_sha'])
    count=lambda key:len({r[key] for r in env})
    require(len(env)==32 and len(checks)==160 and count('family')==8,'coverage')
    require({r['site'] for r in slices}==set(FOCUS),'burst source')
    summary={}
    for arm in calc.ARMS:
        group=[r for r in checks if r['arm']==arm]
        clean=[r for r in group if not r['xy_active_bins'] and not r['spin_active_bins']]
        summary[arm]=dict(quiet=len(clean),xy_hits=[r['site'] for r in group if r['xy_active_bins']],
           spin_hits=[r['site'] for r in group if r['spin_active_bins']],
           same=sum(r['same_trajectory'] for r in group),max_peak=max(r['peak_mm_s'] for r in group),
           median_net=np.median([r['net_mm'] for r in group]),max_net=max(r['net_mm'] for r in group))
    dest.mkdir()
    sizes={}
    for name,data in [('环境',env),('分支',checks),('逐拍',ticks),('超限',slices)]:
        table(dest,name,data);sizes[name]=len(data)
    metadata=dict(offline=True,new_layouts=0,prior=PINS,thresholds=dict(xy=calc.XY,spin=calc.SPIN,
        ticks=10,physical_ms=.5),families=count('family'),prefixes=count('prefix_sha'),unique_holds=count('stop_sha'),
        hold_failures=list(FOCUS),qualified=sum(r['qualified'] for r in env),same_inputs=32,
        verdicts=summary,rows=sizes,per_tick_sites=STUDY,mu_order=g.grade.NAMES,
        wheel_order=['FL','FR','RL','RR'])
    dump(dest/'摘要.json',metadata)
    print('MATCH',sizes,summary,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
