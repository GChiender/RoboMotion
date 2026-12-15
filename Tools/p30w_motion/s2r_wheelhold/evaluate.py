"""Measure identifiable responses without fitting a clock shift or using interpolated command feedback."""
import numpy as np
from s2r_station import lateral as core
from s2r_station.lateral_math import held,wheels
from s2r_station.timing_math import response
from .roll import lat,OLD,real,require,MS,sim,src,WHEELS,GRID,predict
from .parameters import interval,MEASURES,columns

def base_row(k):
    if k in lat.NAMES:
        group=real.load_rows(OLD/'lateral/正式/全段.csv')
        return next(x for x in group if x['clip']==k and x['lead_cutoff_ms']=='2620')
    return next(x for x in real.load_rows(OLD/'drive/正式/全程.csv') if x['sequence']==k and x['arm']=='base')

def verify(k,row):
    for col in ('state_sha','sensor_sha','mit_sha','se2_sha','start_ns','end_ns'):
        require(str(row[col])==base_row(k)[col],'changed baseline '+k+' '+col)

def metrics(left,right):
    def bracket(e):
        return (e['lo_ms'],e['hi_ms']) if e['status']=='observed' else None
    a,b=bracket(left),bracket(right)
    return dict(real=left['status'],sim=right['status'],real_ms=left.get('hi_ms'),sim_ms=right.get('hi_ms'),
        error_ms=b[1]-a[1] if a and b else None,low_ms=b[0]-a[1] if a and b else None,
        high_ms=b[1]-a[0] if a and b else None,screen=interval(a,b))

def motor_start(clip,a,r,z,on,end):
    jt=r['send_ns']
    step=a['t'][0]+np.arange(len(z['history']))*sim.STEP
    ix=(jt>=on-42*MS)&(jt<end)
    times=jt[ix]
    x=r['dq'][ix,3::4][:,columns([j[:2] for j in r['joint_names'][3::4]])]
    y=held(step,z['history'][:,38:],times,sim.STEP)
    require([j[:2] for j in a['names'][-4:]]==list(WHEELS),'wheel mapping')
    pre=(times>=on)&(times<on+300*MS)
    res=[]
    for j,axis in enumerate(WHEELS):
        for threshold in (.05,.1,.2):
            left,right=[wheels(times,d[:,j:j+1],on,end,threshold) for d in (x,y)]
            res.append(dict(clip=clip,wheel=axis,threshold=threshold,
                           wheel_err=real.rms(y[pre,j]-x[pre,j]),**metrics(left,right)))
    return res,real.rms((x-y)[pre])

def effects(k,a,z,d,on,end):
    h=z['history']
    steps=a['t'][0]+np.arange(len(h))*sim.STEP
    hit=(steps>=on)&(steps<end)
    span=hit.sum()
    require(span>=595 and np.all(z['mit'][(z['tick']>=on)&(z['tick']<end),12:,1]==0),'pre-switch')
    out=[]
    for j,axis in enumerate(WHEELS):
        dq=h[hit,38+j]
        u,vis,tau,dry,bias=d[hit,j].T
        work=np.sum(dry*dq)*.0005
        out.append(dict(clip=k,wheel=axis,steps=span,pre_rms=real.rms(dq),peak_speed=max(abs(dq)),
            ctrl_rms=real.rms(u),peak_ctrl=max(abs(u)),viscous_rms=real.rms(vis),contact_rms=real.rms(tau),
            peak_contact=max(abs(tau)),dry_rms=real.rms(dry),peak_dry=max(abs(dry)),
            bias_rms=real.rms(bias),dry_J=work,contact_J=np.sum(tau*dq)*.0005))
    return out

def clip(k,arm,inputs):
    r,a,z,d,previous=predict(k,arm,inputs)
    marker=inputs[2][k]
    on,off=map(int,(marker['start_ns'],marker['stop_ns']))
    # Compare the stimulus against a separate all-zero trajectory under the same plant.
    *_,silent,_,_=predict(k,arm,inputs,True)
    q=core.baseline(k,a,r,z,silent,on)
    info=dict(clip=k,arm=arm)
    rows={}
    axes=[]
    spec=lat.turn_score.whole(info,z,r,a,axes)
    if arm=='SR9':
        verify(k,spec)
        require(real.fingerprint(silent['history'])==base_row(k)['silent_sha'],'silent reference')
    refs={(x['clip'],x['channel']):x for x in real.load_rows(lat.INDEX/'响应.csv')
          if x['clip']==k and x['edge']=='se2'}
    edges=[];segments=[];levels=[]
    core.compare_edges(marker,r,a,z,silent,refs,edges)
    core.windows(k,r,a,z,silent,on,off,segments)
    core.before_walk(levels,k,a,r,z,on)
    end=min(r['raw_target_send_ns'][(r['raw_target_send_ns']>=on)&(r['raw_target'][:,3,4]==3)][0],
            z['tick'][np.flatnonzero(z['walk'])[0]])
    before,pre_rms=motor_start(k,a,r,z,on,end)
    forces=effects(k,a,z,d,on,end)
    detail={x['channel']:x for x in edges}
    targets=[detail[v] for v in a['names']]
    order=[detail[v]['error_ms'] for v in a['names'][-4:]]
    group=detail['wheels']['error_ms']
    clear=all(e['silent_status']=='no_crossing' for e in targets+[detail['wheels']])
    valid=all(e is not None for e in (*order,group)) and clear
    total=dict(**info,valid=valid,group_mae=abs(group) if group is not None else None,
        axis_mae=np.mean(np.abs(order)) if None not in order else None,first_rms=pre_rms,
        wheel_ms=detail['wheels']['same_hi_ms'],real_ms=detail['wheels']['real_hi_ms'],
        error_ms=group,group_screen=detail['wheels']['screen4'],quiet=clear,
        **{label:sum(v['screen4']==label for v in targets) for label in ('within','outside','uncertain','unknown')})
    total.update({'post_'+col:segments[-1][col] for col in ('leg','wheel','gyro','yaw_deg','tilt_deg')})
    total.update(kd_ms=detail['enter']['same_hi_ms'],feed_peak=levels[0]['same_effort_peak'],
                 real_feed_peak=levels[0]['real_effort_peak'],strict_pre=levels[0]['same_status'])
    spec.update(on=on,off=off,previous=previous,physics_steps=len(z['history']),silent_sha=real.fingerprint(silent['history']),
                signal_sha=real.fingerprint(d),command_sha=real.fingerprint(r['cmd_t'],r['cmd']))
    require(q['joint_idle_peak']>=0 and not spec['corrections'],'seed')
    result={'预测':[spec],'逐轴':axes,'边沿':edges,'时段':segments,'阈值':levels,'各轮':before,
            '受力':forces,'静默':[q],'评估':[total]}
    for batch in result.values():
        for record in batch:record['arm']=arm
    return result
