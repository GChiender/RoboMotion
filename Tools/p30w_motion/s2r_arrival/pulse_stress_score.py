"""Independently score a matched set of finite-duration yaw holding tests."""
import hashlib,sys
from pathlib import Path
import numpy as np
from s2r_arrival import pulse_stress as ps,drift_score,pulse
from s2r_frontier.loss import measures
from s2r_async.ground_score import yaw
from s2r_mission.branch import read,csv_out,require,m

TOL=1.e-10


def residuals(command,common):
    require(command.ndim==2 and command.shape[1]==4 and len(command)>0 and
            command.shape==common.shape and np.isfinite([command,common]).all(),'shape or values')
    require(np.allclose(common,common[:,0:1],atol=TOL,rtol=0),'reference not common')
    d=command@np.array([-.25,.25,-.25,.25])
    return d,command.mean(1),abs(command-common).max(1)


def clear(x,i):
    require(x.ndim==1 and 0<=i<len(x) and np.isfinite(x).all(),'bad index')
    nz=np.flatnonzero(abs(x[i:])>TOL)
    if not len(nz):return i
    last=i+int(nz[-1])
    return last+1 if last+1<len(x) else None


def stats(p,v,begin):
    metrics=measures(p[begin-1:],v[begin:])
    y=np.rad2deg(np.unwrap(yaw(p[begin-1:])))
    return dict(mm=metrics['peak_mm'],deg=float(abs(y-y[0]).max()),quiet=metrics['stable_ms'])


def compare(a,b,site,case,arm,item,h,goal):
    start,first,cut=[int(item[k]) for k in ('start','first','cut')]
    i=first-start+1
    pos=cut-start+1
    require(pos==i+10,'fork clock')
    shared=i+50 if arm in ('active','frozen') else pos+ps.fork.LENGTH
    def field(name):
        key=arm+'_'+case+'_'+name
        value=a[key]
        require(len(value)==pos+ps.fork.LENGTH and value.shape==b[key].shape and np.isfinite(value).all(),'shape')
        require(np.array_equal(value[:shared],b[key][:shared]),'different prefix '+key)
        return value
    pose,mit,sensor,v,fr,load=map(field,('pose','mit','sensor','peak','mu','load'))
    require(not sensor[1:,-3:].any() and not mit[1:,-4:,[0,1,3]].any(),'nonzero commands')
    require(np.min(load)>=-1.e-8,'load')
    mu,length=ps.fork.CASES[case]
    if length:
        x=fr[pos:pos+length]
        require(np.any(x>0) and np.all(x[x>0]==mu),'wrong friction')
    require(np.allclose(sensor[1:,:2],np.round(pose[:-1,:2],6),rtol=0,atol=TOL),'xy')
    reported=np.round(yaw(pose[:-1]),5)
    if arm=='frozen':reported[pos-1:]=reported[pos-1]
    require(abs(np.angle(np.exp(1j*(reported-sensor[1:,2])))).max()<TOL,'heading')
    ob=np.zeros((len(sensor)-1,5));ob[:,2:5]=sensor[1:,:3]
    wheel=sensor[1:,7:11]
    require(pulse.start(ob[:,4],h)==i-1,'wrong start')
    expected=pulse.reconstruct(wheel,ob,goal,h)
    data=ob.copy()
    data[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
    common=drift_score.common('common',wheel,data,goal,h)
    target=np.zeros_like(common) if arm=='remove' else common
    if arm in ('common','remove'):
        for k in range(pos-1,len(expected)):
            expected[k]=np.clip(target[k],expected[k-1]-.12,expected[k-1]+.12)
    u=mit[:,-4:,2]
    np.testing.assert_allclose(u[1:],expected,atol=TOL,rtol=0)
    require(abs(u[1:]).max()<=1.2 and abs(np.diff(u[1:],axis=0)).max()<=.12000001,'limits')
    delta,avg,added=residuals(u[1:],target)
    extra=clear(added,i-1)
    end=clear(delta,i-1)
    require(extra is not None and extra+1<=i+70 and end is not None,'differential not removed')
    quiet=stats(pose,v,extra+1)
    p=stats(pose,v,pos)
    old=stats(b[arm+'_'+case+'_pose'],b[arm+'_'+case+'_peak'],pos)
    angle=abs(np.rad2deg(np.unwrap(yaw(pose))-yaw(pose)[0]))
    off=i+70
    old_v=stats(b[arm+'_'+case+'_pose'],b[arm+'_'+case+'_peak'],off)
    late=stats(pose,v,off)
    tail=slice(-25,None)
    row=dict(site=site,case=case,arm=arm,trigger_ms=first*20,cut_ms=cut*20,shared_ticks=shared-i,
             yaw_off_ms=(end+1-i)*20,all_extra_off_ms=(extra+1-i)*20,
             final_common_target_nm=common[-1,0],final_mean_nm=avg[-1],final_yaw_nm=delta[-1],
             max_late_extra_nm=added[i+69:].max(),max_late_yaw_nm=abs(delta[i+69:]).max(),
             final_500ms_common_max=abs(avg[tail]).max(),final_500ms_spin_rad_s=v[tail,1].max(),
             final_500ms_speed_m_s=v[tail,0].max(),peak_from_stop_deg=angle.max(),
             peak_from_stop_mm=np.linalg.norm(pose[:,:2]-pose[0,:2],axis=1).max()*1000,
             post_release_mm=quiet['mm'],post_release_deg=quiet['deg'],post_release_stable_ms=quiet['quiet'],
             late_peak_mm=late['mm'],late_deg=late['deg'],old_late_peak_mm=old_v['mm'],old_late_deg=old_v['deg'],
             peak_mm=p['mm'],peak_deg=p['deg'],stable_ms=p['quiet'],
             old_peak_mm=old['mm'],old_peak_deg=old['deg'],old_stable_ms=old['quiet'],
             trajectory=hashlib.sha256(pose.tobytes()).hexdigest())
    timeline=[]
    for j in range(i,len(pose)):
        timeline.append(dict(site=site,case=case,arm=arm,after_trigger_ms=(j-i)*20,
                  mean_nm=avg[j-1],yaw_nm=delta[j-1],common_target_nm=common[j-1,0],residual_nm=added[j-1],
                  spin_rad_s=v[j,1],speed_m_s=v[j,0],rotation_deg=angle[j],
                  mm=np.linalg.norm(pose[j,:2]-pose[pos-1,:2])*1000))
    return row,timeline


def main(root,src,dest):
    require(m.load(src/'manifest.json')==ps.spec(root),'manifest')
    old=read(root/'fork2/fork.csv')
    entries=read(src/'fork.csv')
    require(len(old)==len(entries)==3,'inventory')
    rows=[];curves=[]
    for prev,new in zip(old,entries,strict=True):
        site=prev['site']
        for k in ('site','start','first','cut','source'):require(prev[k]==new[k],k)
        def file(folder,data):
            f=folder/(site+'.npz')
            require(m.sha(f)==data['file'],'hash')
            return f
        path=root/'early'/next(r['path']for r in read(root/'early.csv') if r['trace']==new['source'])
        require(m.sha(path)==new['source'],'stamp')
        with np.load(path) as z:idx=int(z['observations'][int(new['start']),1])
        _,goal,h,_=m.load(path.with_name('review.json'))['tasks'][idx]
        with np.load(file(src,new)) as a,np.load(file(root/'fork2',prev)) as b:
            for case in ps.fork.CASES:
                for arm in ps.fork.ARMS:
                    r,series=compare(a,b,site,case,arm,new,h,goal)
                    rows.append(r);curves.extend(series)
                    print(site,case,arm,r['yaw_off_ms'],r['all_extra_off_ms'],*[round(r[k],4) for k in ('final_mean_nm','peak_mm','peak_deg','post_release_mm','post_release_deg','peak_from_stop_deg')])
    require(len(rows)==36 and len(curves)==36*230,'completeness')
    dest.mkdir()
    csv_out(dest/'撤力核验.csv',rows);csv_out(dest/'逐拍力矩.csv',curves)
    print('unique',len({r['trajectory'] for r in rows}))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
