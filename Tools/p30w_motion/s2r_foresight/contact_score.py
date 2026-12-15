"""Compute off-board scores only once the SE2 rollout has returned."""
import numpy as np
from s2r_unseen.phase_math import event,drift
from .contact_stream import static,World,ORDER,LABELS,real,require,ref,sim,MS,fingerprint
from .contact_math import rim,regimes

def observed(r,t):
    g=static.Geometry(World().model)
    jt,it=r['send_ns'],r['raw_imu_send_ns']
    a=t[0]-3000*MS
    b=t[0]-2000*MS
    centres,ax=g(np.median(r['q'][jt.searchsorted(a):jt.searchsorted(b)],axis=0))
    normal,_=static.plane(centres,ax)
    imu=r['raw_imu'][:,6:10]
    pre=imu[it.searchsorted(a):it.searchsorted(b)]
    old=static.unit(static.up(pre).mean(axis=0))
    rotation,roll,pitch=static.fit_rot(old,normal)
    np.testing.assert_allclose(rotation@old,normal,atol=1.e-9)
    query=t[1:]
    j=jt.searchsorted(query,'right')-1
    i=it.searchsorted(query,'right')-1
    require(i[0]>=0 and j[0]>=0 and max(query-jt[j])<=4*MS and max(query-it[i])<=10*MS,'asof')
    up=static.up(imu[i])
    heights=[]
    for idx,row in enumerate(r['q'][j]):
        p,ax=g(row)
        n=np.stack([up[idx],rotation@up[idx]])
        h=rim(n@p.T,n@ax.T,.108)
        heights.append((h-h.min(axis=1,keepdims=True))[:,ORDER])
    result=np.asarray(heights)
    meta=dict(plane_roll_deg=roll,plane_pitch_deg=pitch,max_joint_ms=max(query-jt[j])/MS,
              max_imu_ms=max(query-it[i])/MS,proxy_sha=fingerprint(result,jt[j],it[i]))
    return result,meta

def rms(x):
    return float(np.sqrt(np.mean(x*x))) if len(x) else None

def summary(key,arm,r,a,windows,z,tr,height):
    meta=dict(sequence=key,arm=arm)
    axes=[]
    info=ref.turn_score.whole(meta,z,r,a,axes)
    old,=[row for row in real.load_rows(ref.HERE/'正式/全程.csv') if row['sequence']==key and row['arm']=='base']
    for name in (['sensor_sha','se2_sha']+(['state_sha','mit_sha'] if arm=='base' else [])):
        require(info[name]==old[name],name)
    t=a['t']
    h,proof=observed(r,t)
    data=real.score.aligned(r,dict(t=t,axes=a['names'],tick=z['tick'],x=z['history'][::40],mit=z['mit']))
    state=np.stack([data[k][1:] for k in ('actual','sim')])
    delta=state[1]-state[0]
    tick=data['ticks'].searchsorted(t[1:],'right')-1
    mt=r['raw_target_send_ns'][data['k'][tick]]
    require(np.max(abs(data['offset'][tick]))<=1 and (t[1:]-mt).min()>=0 and max(t[1:]-mt)<=10*MS,'causal goals')
    mit=data['mit'][tick,12:,1]
    layers=regimes(tr.normal[:-40].reshape(-1,40,4),height[:-40].reshape(-1,40,4))
    info.update(proof,rr_rmse=rms(delta[:,15]),worst_leg=max(x['rmse'] for x in axes[:12]),
          worst_wheel=max(x['rmse'] for x in axes[12:16]),start_dz_mm=tr.shift*1000,substeps=len(tr.z)-40,
          points_including_tail=tr.points,contact_sha=fingerprint(tr.normal,tr.slip,height))
    group=[];parts=[];proxy=[];phases=[]
    use=sum(windows.values())>0
    np.testing.assert_array_equal(sum(windows.values()),use)
    for ev,mask in windows.items():
        leg=state[:,mask,8:12]@np.array([.25,-.25,-.25,.25])
        periods=event(t[1:][mask],leg,state[:,mask,15])
        angles=np.array([item['angle'] for item in periods])
        phases.append(dict(**meta,event=ev,count=mask.sum(),seconds=len(periods),rr_rmse=rms(delta[mask,15]),
                phase_rms=rms(angles),drift=drift(angles),wheel_rmse=rms(delta[mask,12:]),
                leg_rmse=rms(delta[mask,:12]),gyro_z_rmse=rms(data['gyro'][1:,2][mask])))
    windows={**windows,'cruise':use,'other':~use}
    for ev,mask in windows.items():
        us=np.repeat(mask,40)
        force=tr.normal[:-40][us]
        sq=tr.slip[:-40][us]
        gap=height[:-40][us]
        frame_load=tr.normal[40::40][mask]
        sample=height[40::40][mask]
        relative=sample-sample.min(axis=1,keepdims=True)
        for j,ax in enumerate(LABELS):
            tag=dict(**meta,event=ev,wheel=ax)
            errors=delta[mask,j+12]
            target=mit[mask,j]
            f=force[:,j]
            weight=f.sum()
            long,side=np.sqrt(sq[:,j].sum(0)/weight)
            mode=layers[mask,j]
            group.append(dict(**tag,count=len(mode),steps=len(f),mean_N=f.mean(),peak_N=f.max(),
                loaded=(f>10).mean(),above_mm=(gap[:,j]>.001).mean(),gap_peak_mm=gap[:,j].max()*1000,
                roll_ms=long,lateral_ms=side,slip_ms=np.hypot(long,side),wheel_rmse=rms(errors),
                squared=errors@errors,mit_rmse=rms(target),above10=(gap[:,j]>.01).mean(),
                contact_sq=sq[:,j].sum(),load_total=weight))
            for code,name in ((1,'loaded'),(-1,'air'),(0,'other')):
                keep=mode==code
                err=errors[keep];cmd=target[keep]
                parts.append(dict(**tag,kind=name,count=len(err),rmse=rms(err),mit_rmse=rms(cmd),
                         tracking_rmse=rms(err-cmd),squared=err@err,mit_signed=err@cmd,
                         tracking_signed=err@(err-cmd),mse_share=(err@err)/(errors@errors)))
            for gap_mm in [5,10,15]:
                sim_high=relative[:,j]>gap_mm/1000
                sim_light=frame_load[:,j]<=10
                for i,name in enumerate(('raw','flat')):
                    high=h[mask,i,j]>gap_mm/1000
                    mismatch=high!=sim_high
                    bad=errors[mismatch]
                    proxy.append(dict(**tag,plane=name,threshold_mm=gap_mm,count=len(high),raised=high.sum(),
                        sim_high=sim_high.sum(),sim_light=sim_light.sum(),sim_high_loaded=(sim_high&~sim_light).sum(),
                        sim_low_light=(~sim_high&sim_light).sum(),disagree=mismatch.sum(),
                        real_high_sim_low=(high&~sim_high).sum(),sim_high_real_low=(sim_high&~high).sum(),
                        rmse_disagree=rms(bad),rmse_agree=rms(errors[~mismatch]),
                        mismatch_share=(bad@bad)/(errors@errors)))
    return info,axes,group,parts,proxy,phases
