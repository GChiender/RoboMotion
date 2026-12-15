"""Compare direction-normalised coast windows. Exclude gaps and trials with no wheel excitation."""
import numpy as np
from s2r_transfer.sessions import NAMES,LIMIT,MS,require
from s2r_sweep.clock_math import jumps
from .coast import releases,measure,angles,edges,yaw_rate,reverse
from .coast_source import read

def quality(data,left,right):
    row={}
    valid=True
    for k,(t,x,h) in data.items():
        i,j=t.searchsorted([left,right])
        s=slice(max(0,i-1),min(len(t),j+1))
        dt=np.diff(t[s])/MS
        dh=np.diff(h[s])/MS
        upper=LIMIT.get(k,50)
        good=(len(dt)>0 and t[s][0]<=left and t[s][-1]>=right and dt.max()<=upper)
        valid=valid and good
        row.update({k+'_n':s.stop-s.start,k+'_max_ms':dt.max(),k+'_host_ms':dh.max(),
                    k+'_bad':int((dt>upper).sum()),k+'_host20':int((dh>20).sum())})
        if k=='target':row['jumps']=jumps(x[s])
        if k=='state':row['errors']=int((x[s,:,6]!=0).sum())
    return dict(start=left,end=right,valid=int(valid and not row['jumps'] and not row['errors']),**row)

def analyze(key,rec,trial,rows,lock):
    on,off,sign=rec['on'],rec['off'],rec['sign']
    limit=min(rec['bound'],off+1600*MS)
    data,coverage=read(rec,limit,lock)
    for row in coverage:rows['副本'].append(dict(key=key,**row))
    t,x,_=data['imu']
    mt,m,_=data['target']
    st,s,_=data['state']
    ct,u,_=data['cmd']
    j,h,b=edges(ct,u)[0]
    require(ct[j]==on and ct[h]==off and b==len(ct) and rec['n']==h-j,'pulse')
    if trial:
        require(trial['off']==off and trial['peak']==rec['peak'] and trial['nonzero']==h-j,'link')
    a=angles(t,x)
    rate=yaw_rate(x[:,6:],x[:,3:6])
    def assess(stage,left,right):
        z=quality(data,left,right)
        rows['时钟'].append(dict(key=key,stage=stage,**z))
        return z['valid']
    active=assess('active',on,off)
    full=assess('pulse+600',on,off+600*MS)
    q=int(mt.searchsorted(on))
    peak=np.max(abs(m[q:,3::4,1]),axis=0)
    row=dict(key=key,trial=trial.get('trial',''),**rec,limit=limit,seconds=(off-on)/1e9,
             minimum=np.min(abs(u[j:h,2])),peak_target=peak.max(),active=active,full=full)
    rows['动作'].append(row)
    if active:
        _,_,delta=measure(t,a,on,off,limit)
        row.update(active_gyro=delta[0],active_yaw=delta[1])
    if not np.all(peak):
        row['grade']='未激励四轮'
        return
    indices=q+np.array(releases(m[q:]))
    hold=mt[indices.max()]
    delay=(hold-off)/MS
    require(hold+410*MS<limit and hold>off,'late release')
    segment=assess('tail',off-100*MS,hold+400*MS)
    primary=assess('pulse+tail',on,hold+400*MS)
    row.update(grade='全段' if primary else ('仅尾段' if segment else '缺口'),
               hold=hold,delay_ms=delay,delay_prev_ms=(mt[indices.max()-1]-off)/MS,
               spread_ms=np.ptp(mt[indices])/MS,primary=primary,
               hold_feedforward=np.abs(m[indices.max():,3::4,2]).max())
    if not segment:return
    if key in ('C9','C10'):
        from .coast_source import source,track
        import json
        name='原地'+('左' if sign>0 else '右')+'旋_001'
        meta=json.loads(track(source('C')/'分动作数据'/name/'manifest.json',lock).read_bytes())
        mono=data['cmd'][2]
        require(meta['start_ns']<mono[j]<mono[h]<meta['end_ns'],'manual label')
        row['trial']=name
        row['manual_issues']=json.dumps(meta['issues'],sort_keys=True)
    w=st.searchsorted(hold)
    feedback=s[:,3::4,1]
    gap=(feedback[:,2]+feedback[:,3]-feedback[:,0]-feedback[:,1])*.5
    cmd_index=mt.searchsorted(st[w:st.searchsorted(hold+400*MS)],side='right')-1
    require((cmd_index>=indices.max()).all(),'commands before release')
    for n,axis in enumerate(NAMES):
        idx=indices[n//4] if n%4==3 else None
        k=st.searchsorted(hold+400*MS)
        ch=s[w:k,n,:2]
        u_at_state=m[cmd_index,n,:]
        field=int(idx is not None)
        tracking=ch[:,field]-u_at_state[:,field]
        rows['16轴'].append(dict(key=key,axis=axis,release_ns=mt[idx] if idx is not None else '',
            tracking_rmse=np.sqrt(np.mean(tracking**2)),tracking_field=('dq' if field else 'q'),
            command_age_max_ms=np.max(st[w:k]-mt[cmd_index])/MS,
            effort_mean=np.mean(m[indices.max():,n,2]),effort_peak=np.max(abs(m[indices.max():,n,2])),
            effort_hits=int(np.count_nonzero(m[indices.max():,n,2])),
            release_prev_ns=mt[idx-1] if idx is not None else '',q_range=np.ptp(ch[:,0]),
            dq_peak=np.max(abs(ch[:,1])),dq_mean=np.mean(ch[:,1]),dq_rms=np.mean(ch[:,1]**2)**.5,
            dq_at_hold=ch[0,1],dq_end=ch[-1,1],state_first_ns=st[w],state_last_ns=st[k-1],
            command_peak=np.max(abs(m[q:indices.max(),n,1])),kp_hold=m[indices.max(),n,3],
            kd_hold=m[indices.max(),n,4],command_dq_hold=m[indices.max(),n,1]))
    for phase,left,right in [('lead',off,hold),('se2_400',off,off+400*MS),
                             *[(f'mit_{ms}',hold,hold+ms*MS) for ms in (100,200,400,1000)]]:
        if right+10*MS>=limit:continue
        if phase=='mit_1000' and not assess(phase,left,right):continue
        i,l,delta=measure(t,a,left,right,limit)
        direction=sign*delta
        entry=st.searchsorted(left)
        exit_idx=st.searchsorted(right)
        val=dict(key=key,phase=phase,begin=t[i],last=t[l],span_ms=(t[l]-t[i])/MS,
                 gyro=delta[0],yaw=delta[1],along=direction[0],along_q=direction[1],
                 rate_at_start=sign*rate[i],rate_end=sign*rate[l],
                 rl_at_start=sign*gap[entry],rl_mean=sign*gap[entry:exit_idx].mean(),
                 rl_end=sign*gap[exit_idx])
        rows['分窗'].append(val)
        row[phase]=direction[0]
        if phase=='mit_400':
            row.update(projected_yaw=direction[1],rate=val['rate_at_start'],wheel=val['rl_at_start'],
                    residual=val['rl_mean'],max_sample_ms=max((t[i]-left)/MS,(t[l]-right)/MS))
            reverse_idx=reverse(t[i:l+1],sign*rate[i:l+1])
            if reverse_idx is not None:
                row['reverse_ms']=(t[i+reverse_idx]-hold)/MS
            # Adjacent IMU anchor ±1 sample at both endpoints, common offset.
            jitter=sign*(a[l-1:l+2,0]-a[i-1:i+2,0])
            row.update(min_adjacent=jitter.min(),max_adjacent=jitter.max(),
                end_cmd=abs(u[h-1,2]),end_mean=np.mean(abs(u[ct.searchsorted(off-100*MS):h,2])),
                mean_rate_100=sign*rate[t.searchsorted(off-100*MS):t.searchsorted(off)].mean(),
                feedforward_packets=int(np.any(m[indices.max():,3::4,2]!=0,axis=1).sum()),
                lead_mit_peak=np.max(abs(m[mt.searchsorted(off):indices.max(),3::4,1])))
