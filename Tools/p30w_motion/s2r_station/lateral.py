"""Compare C measurements and free SR9 without fitting a time shift or policy."""
import sys
from pathlib import Path

import numpy as np
from .lateral_run import (HERE,INDEX,NAMES,PINS,load,extract,predict,
                          real,sim,src,turn_score,require,sha,MS,fingerprint)
from .lateral_math import leg,edge,held,compare,wheels
from .timing_math import response,transition,pulses
from s2r_still.real import table,save,rms


def observe(on,off,ct,c,mt,m,it,g,jt,dq,blank=False):
    """All arrays in board joint order. Sample each channel at its own rate."""
    (i,j),=pulses(c)
    kd=m[:,3::4,4]
    require((kd==kd[:,:1]).all(),'KD')
    if blank:
        require(np.all(kd==5),'unexpected walking')
        end=on+300*MS
        result={'leg':leg(mt,m[:,np.arange(16)%4!=3,0],on,end)}
    else:
        state,a,b=transition(ct,i,j,mt[-1],mt,kd[:,0])
        require(state=='paired','mode')
        result={'leg':leg(mt,m[:,np.arange(16)%4!=3,0],on,mt[a]),
                'enter':edge(mt,a,on),'leave':edge(mt,b,off)}
        end=min(mt[a]+300*MS,mt[b])
    values={'gyro':(it,abs(g).max(1),10),'all16':(jt,abs(dq).max(1),4),
            'wheels':(jt,abs(dq[:,3::4]).max(1),4)}
    for k,axis in enumerate(src.NAMES):
        values[axis]=(jt,abs(dq[:,k]),4)
    for key,(t,y,gap) in values.items():
        result[key]=response(t,y,on,end,gap*MS)
    return result


def compare_edges(row,r,a,z,null,refs,edges):
    name=row['clip']
    on,off=map(int,[row['start_ns'],row['stop_ns']])
    command=(on,off,r['cmd_t'],r['cmd'])
    mt,it,jt=r['raw_target_send_ns'],r['raw_imu_send_ns'],r['send_ns']
    actual=observe(*command,mt,r['raw_target'],it,r['raw_imu'][:,3:6],jt,r['dq'])
    for key,d in actual.items():
        if key in ('enter','leave'):
            require(d['hi_ms']==float(row[key+'_ms']),'mode against reference')
        elif key=='leg':
            require(d['hi_ms']==float(row['leg_hi_ms']),'MIT against reference')
        else:
            ref=refs[name,key]
            require(d['status']==ref['status'] and (d['status']!='observed' or
                    all(int(ref[s])==d[s] for s in ('previous_ns','first_ns','confirm_ns'))),'response')
    order=[list(a['names']).index(axis) for axis in src.NAMES]
    first,last=a['t'][0],a['t'][-1]
    bt,bi,bj=[t[(t>=first+12*MS)&(t<=last)] for t in (mt,it,jt)]

    def views(p,common,blank=False):
        h=p['history']
        step=first+np.arange(len(h))*sim.STEP
        t=p['tick']
        q=p['mit'][:,order]
        speed=h[:,26:][:,order]
        if common:
            return observe(*command,bt,held(t,q,bt,10*MS),bi,held(step,h[:,7:10],bi,sim.STEP),
                           bj,held(step,speed,bj,sim.STEP),blank)
        return observe(*command,t,q,step,h[:,7:10],step,speed)
    matched=views(z,True)
    native=views(z,False)
    blank=views(null,True,True)
    for channel,left in actual.items():
        right=matched[channel]
        low,high,error,status=compare(left,right)
        item=dict(clip=name,channel=channel,relative_to='SE2_off' if channel=='leave' else 'SE2_on',
                  error_ms=error,lo_ms=low,hi_ms=high,screen4=status)
        for label,event in [('real',left),('same',right),('native',native[channel]),
                            ('silent',blank.get(channel,dict(status='no_switch')))]:
            for field in ('status','lo_ms','hi_ms','confirm_ms'):
                item[label+'_'+field]=event.get(field)
        edges.append(item)


def windows(name,r,a,z,null,on,off,rows):
    t=a['t']
    tick=z['tick']
    v=turn_score.score.aligned(r,dict(t=t,x=z['history'][::40],axes=a['names'],tick=tick,mit=z['mit']))
    legs=v['sim']-v['actual']
    # MIT ticks are scored nearest on the published board cadence, with an explicit support limit.
    for label,left,right in [('idle',t[0]+1,on),('entry',on,on+300*MS),
                              ('active',on+300*MS,off),('stop',off,t[-1]+1),('post',on,t[-1]+1)]:
        x=(t>=left)&(t<right)
        y=(tick>=left)&(tick<right)&(abs(v['offset'])<=1)
        h=null['history'][::40][x]
        w=v['sim'][x,12:]
        actual=v['actual'][x,12:]
        rows.append(dict(clip=name,window=label,frames=x.sum(),ticks=y.sum(),
                     leg=rms(legs[x,:12]),wheel=rms(legs[x,12:]),gyro=rms(v['gyro'][x]),
                     yaw_deg=rms(v['yaw'][x]),tilt_deg=rms(v['tilt'][x]),
                     mit_leg=rms(v['mit'][y,:12,0]),mit_wheel=rms(v['mit'][y,12:,1]),
                     real_wheel_rms=rms(actual),sim_wheel_rms=rms(w),
                     silent_wheel_rms=rms(h[:,38:42]),silent_gyro_rms=rms(h[:,7:10])))



def baseline(name,a,r,z,null,on):
    first=a['t'][0]
    h=z['history']
    steps=first+np.arange(len(h))*sim.STEP
    # All control and physics samples strictly before the first nonzero packet must match.
    np.testing.assert_array_equal(h[steps<on],null['history'][steps<on])
    np.testing.assert_array_equal(z['mit'][z['tick']<on],null['mit'][z['tick']<on])
    jt,mt=r['send_ns'],r['raw_target_send_ns']
    jt=jt[(jt>on-35*MS)&(jt<on)]
    mt=mt[(mt>=on-510*MS)&(mt<on)]
    seq=held(z['tick'],z['mit'][:,:12,0],mt,10*MS)
    x=held(steps,h[:,26:],jt,sim.STEP)
    active=z['tick'][np.flatnonzero(np.any(z['shaped'],axis=1))[0]]
    move=z['tick'][np.flatnonzero(z['walk'])[0]]
    q=z['mit'][:,:12,0]
    delta=q-null['mit'][:,:12,0]
    k=np.flatnonzero(abs(delta).max(1)>1e-8)[0]
    i=np.flatnonzero(abs(delta).max(1)>.02)[0]
    ref=np.flatnonzero(mt<=on-500*MS)[-1]
    state=np.flatnonzero(jt<=on-30*MS)[-1]
    return dict(clip=name,leg_idle_peak=float(abs(seq[ref:]-seq[-1]).max()),
         joint_idle_peak=float(abs(x[state:]).max()),
         shaped_start_ms=(active-on)/MS,switch_ms=(move-on)/MS,
         first_effect_ms=(z['tick'][k]-on)/MS,first_effect_over_02_ms=(z['tick'][i]-on)/MS)



def before_walk(rows,name,a,r,z,on):
    enter=z['tick'][np.flatnonzero(z['walk'])[0]]
    m,mt=r['raw_target'],r['raw_target_send_ns']
    t=mt[(mt>=on)&(mt<enter)&(m[:,3,4]==5)]
    end=min(mt[(mt>=on)&(m[:,3,4]==3)][0],enter)
    t=t[t<end]
    wheel_real=held(mt,m[:,3::4],t,0)
    wheel_pred=held(z['tick'],z['mit'][:,12:],t,10*MS)
    jt=r['send_ns']
    mask=(jt>=on-40*MS)&(jt<end)
    step=a['t'][0]+np.arange(len(z['history']))*sim.STEP
    obs=r['dq'][mask,3::4]
    pred=held(step,z['history'][:,38:42],jt[mask],sim.STEP)
    for threshold in (.05,.10,.20):
        row=dict(clip=name,threshold=threshold,cutoff_ms=(end-on)/MS)
        for label,q,dq in [('real',wheel_real,obs),('same',wheel_pred,pred)]:
            require((q[:,:,4]==5).all() and not q[:,:,1].any(),'axle pre-switch hold')
            event=wheels(jt[mask],dq,on,end,threshold)
            for key in ('status','lo_ms','hi_ms'):
                row[label+'_'+key]=event.get(key)
            row[label+'_effort_peak']=abs(q[:,:,2]).max()
            row[label+'_speed_peak']=abs(dq[jt[mask]>=on]).max()
        rows.append(row)


def main(folder):
    data,source=load()
    _,_,template,_=sim.archive('CL2')
    refs={(row['clip'],row['channel']):row for row in real.load_rows(INDEX/'响应.csv')
          if row['clip'] in NAMES and row['edge']=='se2'}
    require(len(refs)==4*19,'reference')
    sweep=[]
    axes,edges,runs,segments,bases=[],[],[],[],[]
    for row in real.load_rows(INDEX/'脉冲.csv'):
        name=row['clip']
        if name not in NAMES:
            continue
        for lead in (620,2620):
            batches=(runs,axes,edges,segments,bases,sweep)
            offsets=[len(b) for b in batches]
            r,a,gaps=extract(data,row,template,lead)
            z,prior,null=predict(name,r,a)
            run=turn_score.whole(dict(clip=name),z,r,a,axes)
            on,off=map(int,[row['start_ns'],row['stop_ns']])
            run.update(on=on,off=off,last_seed_ns=prior,cmd_sha=fingerprint(r['cmd_t'],r['cmd']),
                       silent_sha=fingerprint(null['history']),physics_steps=len(z['history']),
                       **{k+'_gap_ms':v for k,v in gaps.items()})
            runs.append(run)
            compare_edges(row,r,a,z,null,refs,edges)
            windows(name,r,a,z,null,on,off,segments)
            print(name,run['physics_steps'],run['wheel_rmse'],flush=True)
            before_walk(sweep,name,a,r,z,on)
            bases.append(baseline(name,a,r,z,null,on))
            for batch,k in zip(batches,offsets):
                for record in batch[k:]:
                    record['lead_cutoff_ms']=lead
    require(len(axes)==152 and len(edges)==176 and len(runs)==8 and len(segments)==40,'scope')
    table(folder/'静默.csv',bases)
    table(folder/'轮切换前.csv',sweep)
    table(folder/'全段.csv',runs)
    table(folder/'分段.csv',segments)
    table(folder/'逐轴.csv',axes)
    table(folder/'响应.csv',edges)
    save(folder/'记录.json',dict(device=src.DEVICE,urdf=src.SHA,real_source=source,index=PINS,
                            plan=sha(HERE/'plan.md'),secondary=sha(HERE/'diagnostic.md'),sensitivity=sha(HERE/'sensitivity.md'),
                            threshold=sha(HERE/'threshold.md'),offline=True,independent_validation=False,post_initial_state_injections=0,
                            timing_pairs=len(refs),steps=2*sum(x['physics_steps'] for x in runs)))


if __name__=='__main__':
    main(Path(sys.argv[1]))
