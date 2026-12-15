"""Paired command and sensor clocks. A mode transition is not an isolated joint onset."""
from pathlib import Path
import sys,collections
import numpy as np
import joint_response as jr
from s2r import yaw
from s2r_clock.edge import quality,write,table
from s2r_margin.gravity import sample
from s2r_passage.ground_math import rotation
from .change_math import MS,jump,large,cross
from .change_roll import B,HERE,LOCK,DEV,CHECK,archived,base,sha,require

def measurement(axis,mt,mit,t,q,v,at,**extra):
    i=mt.searchsorted(at)
    require(mt[i]==at,'edge')
    changes=[dict(send_ns=int(at),field=jr.CONTROL[k],joint=name)
             for j,name in enumerate(axis) for k in np.flatnonzero(mit[i,j]!=mit[i-1,j])]
    window=dict(joint_names=axis,target_send_ns=mt,target=mit,target_fields=jr.CONTROL,
                send_ns=t,q=q,dq=v,**extra)
    rows=jr.estimate_response(window,dict(changes=changes))['joints']
    require([r['joint'] for r in rows]==list(axis),'missing MIT changes')
    return [r['real'] for r in rows]


def frame(name,axis,sign,t,u,jt,q,v,release,attrib):
    i=t.searchsorted(release)
    require(t[i]==release and np.all(u[i-1,-4:,4]==3) and np.all(u[i,-4:,4]==5)
            and np.all(u[i,-4:,1]==0),'mode')
    out=[]
    a=jt.searchsorted(release)
    rows={}
    for j,label in enumerate(axis):
        leg=j<12
        group=('hip','thigh','calf','wheel')[j//4]
        what='position_rad' if leg else 'velocity_rad_s'
        var=u[:,j,0 if leg else 1]
        delta=jump(t,var,release,release+300*MS,leg)
        before=(jt>=release-30*MS)&(jt<release)
        early=(jt>=release)&(jt<release+20*MS)
        pulse=(jt>=release)&(jt<release+120*MS)
        reading=(q if leg else v)[:,j]
        alt=attrib[j]
        pair={f'{s}_{field}':u[k,j,c] for s,k in [('old',i-1),('stand',i)]
              for c,field in enumerate(jr.CONTROL)}
        out.append(dict(event=name,joint=label,group=group,source=sign,field=what,edge_ns=release,**delta,
          hip_trigger=large(delta['delta']) if j<4 else None,**pair,
          last_q=q[a-1,j],last_dq=v[a-1,j],prior_dq_peak=max(abs(v[before,j])),
          first_after_ms=(jt[a]-release)/MS,feedback_step=reading[a]-reading[a-1],
          feedback_peak20=max(abs(reading[early]-reading[a-1])),feedback_peak120=max(abs(reading[pulse]-reading[a-1])),
          status=alt['status'],delay_ms=alt['delay_ms'],channel=alt['channel'],
          baseline_delta_Nm=alt.get('command_effort_change_nm_at_baseline')))
    return out


def intervene(event,z):
    x=z['branch'];f=z['tau']
    y=np.array([np.degrees(yaw(v[:,[4,5,6,3]])) for v in x])
    y-=y[:,:1]
    out=[]
    for k,axis in enumerate([*z['axis'],'four_hips']):
        dx=x[0]-x[k+1]
        df=f[0]-f[k+1]
        first=np.flatnonzero(abs(df).max(1)>1e-10)
        delay=z['delay'][min(k,15)] if k<16 else z['delay'][0]
        require(len(first) and first[0]>=delay and not dx[:delay+1].any(),'pre-effect')
        sep=np.flatnonzero(abs(dx).max(1)>1e-10)
        row=dict(event=event,joint=axis,model_delay_ms=delay/2,torque_at_ms=first[0]/2,
                 state_at_ms=sep[0]/2,initial_Nm=max(abs(df[first[0]])),
                 base120_deg=y[0,240],held120_deg=y[k+1,240],delta120_deg=y[0,240]-y[k+1,240],
                 base300_deg=y[0,600],held300_deg=y[k+1,600],delta300_deg=y[0,600]-y[k+1,600])
        if k<16:
            row.update(q_departure_ms=cross(dx[:41,10+k],.0015),dq_departure_ms=cross(dx[:41,26+k],.02),
                       peak20_q=max(abs(dx[:41,10+k])),peak20_dq=max(abs(dx[:41,26+k])))
        out.append(row)
    return out


def process(out,key,raw,args):
    prior=archived(key+'_0_0.npz')
    axis=list(prior['axes'])
    source=base.D/'备份/全场母源.npz' if key in CHECK else base.INPUT/(base.FILES[key]+'.npz')
    require(sha(source)==base.PINS[source],'raw file')
    ids=[list(raw['joint_names']).index(n) for n in axis]
    with np.load(source) as d:
        require(list(d['target_fields'])==jr.CONTROL+['heart'],'target labels')
        extra=dict(mono_ns=d['mono_ns'],target_mono_ns=d['raw_target_mono_ns'],
                   err_num=d['err_num'],state_num=d['state_num'])
    ct,cmd=raw['cmd_t'],raw['cmd']
    tr,imu=raw['raw_imu_send_ns'],raw['raw_imu']
    reports=[];rawrows=[];diff=[];branches=[];timing=[]
    for k,(name,at) in enumerate(base.labels(raw,key).items()):
        with np.load(out/(name+'.npz')) as f:z=dict(f)
        edge=int(z['edge'])
        evidence=archived(name+'_probe.npz')
        require(at==evidence['at'] and edge==prior['switch'][k] and axis==list(z['axis']),'linked clocks')
        i=ct.searchsorted(at,'right')-1
        require(not np.any(cmd[i]),'nonzero at MIT')
        j=np.flatnonzero(np.any(cmd[:i]!=0,axis=1))[-1]+1
        s=ct[j]
        require(0<at-s<400*MS and not np.any(cmd[j:i+1]),'SE2 alignment')
        def window(t):return (t>=at-85*MS)&(t<=at+330*MS)
        on=window(raw['raw_target_send_ns']);feed=window(raw['send_ns'])
        mt=raw['raw_target_send_ns'][on]
        jt=raw['send_ns'][feed]
        u=raw['raw_target'][on][:,ids]
        q=raw['q'][feed][:,ids];v=raw['dq'][feed][:,ids]
        host={name1:x[on if 'target' in name1 else feed] if x.ndim==1 else x[feed][:,ids] for name1,x in extra.items()}
        qual=quality(mt,u[:,:,6])
        require(not qual['board_gaps'] and not qual['heartbeat_skips'] and (host['err_num']==0).all()
                and (host['state_num']==4096).all() and max(np.diff(jt))<=4*MS,'raw coverage')
        np.testing.assert_array_equal(evidence['mit'][evidence['mt'].searchsorted(mt)],u[:,:,:6])
        u=u[:,:,:6]
        real_resp=measurement(axis,mt,u,jt,q,v,at,**host)
        rr=frame(name,axis,'real',mt,u,jt,q,v,at,real_resp)
        # The time origin shifts to the model's own edge, with original feedback sample offsets.
        st=jt-at+edge
        values=sample(z['t'],z['x'][:,10:],st)
        tick=z['tick'];mit=z['mit']
        grid=np.arange(edge-82*MS,edge+331*MS,2*MS)
        held=mit[tick.searchsorted(grid,'right')-1]
        sim_resp=measurement(axis,grid,held,st,values[:,:16],values[:,16:],edge)
        ss=frame(name,axis,'sr9',tick,mit,st,values[:,:16],values[:,16:],edge,sim_resp)
        rawrows.extend(rr+ss)
        for a,b in zip(rr,ss,strict=True):
            equal=all(a[p+'_'+field]==b[p+'_'+field] for p in ('old','stand') for field in jr.CONTROL)
            valid=equal and a['status']==b['status']=='estimated' and a['channel']==b['channel']
            diff.append(dict(event=name,joint=a['joint'],group=a['group'],channel=a['field'],
                 real=a['delta'],sr9=b['delta'],error=b['delta']-a['delta'],same_sign=int(a['delta']*b['delta']>0),
                 real_hold=a['held_ms'],sim_hold=b['held_ms'],real_censored=a['held_censored'],
                 sim_censored=b['held_censored'],real_status=a['status'],sim_status=b['status'],
                 same_mit=int(equal),timing_pair=int(valid)))
        def summary(block,side):
            h=np.array([r['delta'] for r in block[:4]])
            maximum=max(abs(h))
            n=np.argmax(abs(h))
            cap=max(abs(r['last_q']) for r in block[12:])>=12.49
            return {side+'_'+p:y for p,y in dict(max_rad=maximum,axis=axis[n],signed_rad=h[n],
                     hip_count=sum(abs(h)>=.2),trigger=large(maximum),clip=int(cap),both=int(cap and large(maximum)),
                     prior_ms=block[n]['previous_ms'],hold_ms=block[n]['held_ms'],over_ms=block[n]['over_ms'],
                     peak_qstep=max(abs(r['feedback_step']) for r in block[:4])).items()}
        require(max(abs(z['x'][196,22:26]))>=12.49 if summary(ss,'sr9')['sr9_clip'] else max(abs(z['x'][196,22:26]))<12.49,'wheel input')
        timing_quality={label+'_max_ms':max(np.diff(clock))/MS for label,clock in host.items() if label.endswith('mono_ns')}
        reports.append(dict(event=name,**timing_quality,se2_ns=s,before_se2=cmd[j-1,2],mit_ns=at,sim_mit_ns=edge,
            real_from_se2_ms=(at-s)/MS,sr9_from_se2_ms=(edge-s)/MS,clock_gap_ms=(edge-at)/MS,
            **summary(rr,'real'),**summary(ss,'sr9'),**qual))
        rows=intervene(name,z)
        branches+=rows
        for w in [0,20,60,120,300]:
            if not w:
                measured=rotation(tr,imu[:,6:10],s,at)
                predicted=rotation(prior['t'],prior['x'][:,[4,5,6,3]],s,edge)
                window_name='SE2_to_MIT'
            else:
                measured=rotation(tr,imu[:,6:10],at,at+w*MS)
                predicted=rotation(z['t'],z['x'][:,[4,5,6,3]],edge,edge+w*MS)
                window_name='MIT_'+str(w)
            timing.append(dict(event=name,phase=window_name,real_deg=measured,sim_deg=predicted,
                               sim_minus_real=predicted-measured))
        with (out/(name+'_real.npz')).open('xb') as f:
            sensor=(tr>=s-100*MS)&(tr<=at+330*MS)
            commands=(ct>=s-100*MS)&(ct<at+335*MS)
            np.savez_compressed(f,axis=axis,state_ns=jt,mit_ns=mt,mit=u,heart=raw['raw_target'][on][:,ids,6],
                                q=q,dq=v,imu_ns=tr[sensor],imu=imu[sensor],se2_ns=ct[commands],se2=cmd[commands],
                                release=at,zero=s,**host)
    return reports,rawrows,diff,branches,timing


def run(out):
    blocks=[[] for _ in range(5)]
    for keys in (DEV,CHECK):
        for key,raw,args,_ in base.read(keys):
            for rows,data in zip(blocks,process(out,key,raw,args),strict=True):rows.extend(data)
    for name,data in zip(['切换','边沿','逐轴','干预','余转'],blocks):
        table(out/(name+'.csv'),data)
    counts={tag:dict(collections.Counter(r['status'] for r in blocks[1] if r['source']==tag))
            for tag in ['real','sr9']}
    write(out/'回执.json',dict(archive=LOCK,plan=sha(HERE/'plan.md'),estimator=sha(Path(jr.__file__)),
           inputs={str(k):v for k,v in base.PINS.items()},counts=counts,
           outputs={p.name:sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.npz','.csv')}))
    print(counts)


if __name__=='__main__':run(Path(sys.argv[1]))
