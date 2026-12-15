"""Independent mechanical and control checks for offline post-activation forks."""
from pathlib import Path
import sys,hashlib
import numpy as np
from s2r_arrival import drift_traction as fork,drift_score as ds
from s2r_frontier.loss import measures
from s2r_async.ground_score import yaw
from s2r_mission.branch import csv_out,read,m,require

def evaluate(src,out):
    spec=m.load(out/'index.json')
    require(spec==dict(code=m.sha(Path(fork.__file__)),hold=m.sha(Path(fork.drift.__file__)),plan=m.sha(fork.PLAN),
        archive=m.sha(src.with_suffix('.csv')),length=fork.LENGTH,cases={k:list(v) for k,v in fork.CASES.items()},arms=list(fork.ARMS)),'plan')
    ref={r['site']:r for r in read(src.with_suffix('.csv')) if r['threshold']=='3.5'}
    rows=[];curves=[]
    items=read(out/'fork.csv')
    require(sorted(r['site'] for r in items)==['P04','P46','P69'],'sites')
    for item in items:
        site=item['site'];f=src/ref[site]['path'];archive=out/(site+'.npz')
        require(m.sha(f)==ref[site]['trace']==item['source'] and m.sha(archive)==item['file'],'hashes')
        start,first,cut=map(int,(item['start'],item['first'],item['cut']))
        require(first*20==int(ref[site]['first_ms']) and cut==first+10 and first>start,'ticks')
        pos=cut-start+1
        with np.load(f) as tr,np.load(archive) as a:
            states=tr['plant'];cmd=tr['command'];obs=tr['observations'];mit=tr['mit']
            require(not cmd[start:cut].any() and cmd[start-1].any(),'start')
            _,goal,h,_=m.load(f.with_name('review.json'))['tasks'][int(obs[start,1])]
            for case,(mu,length) in fork.CASES.items():
                for arm in fork.ARMS:
                    def get(key):
                        val=a[f'{arm}_{case}_{key}']
                        require(len(val)==fork.LENGTH+pos and np.isfinite(val).all(),'data shape')
                        require(np.array_equal(val[:pos],a['active_dry_'+key][:pos]),'prefix')
                        return val
                    p,u,s,v,fr,load=map(get,['pose','mit','sensor','peak','mu','load'])
                    require(np.array_equal(p[:pos],states[start-1:cut,:13]) and np.array_equal(u[:pos],mit[start-1:cut]),'source')
                    require(abs(u[1:,-4:,2]).max()<=1.2 and abs(np.diff(u[1:,-4:,2],axis=0)).max()<=.12000001,'limits')
                    require(not s[1:,-3:].any() and not u[1:,-4:,[0,1,3]].any(),'zero velocity')
                    require(np.all(load>=-1.e-8),'load')
                    if length:
                        x=fr[pos:pos+length]
                        require(np.any(x>0) and np.all(x[x>0]==mu),'applied friction')
                    require(np.allclose(np.round(p[:-1,:2],6),s[1:,:2],rtol=0,atol=1.e-10),'position')
                    expected=np.round(yaw(p[:-1]),5)
                    if arm=='frozen':expected[pos-1:]=expected[pos-1]
                    err=np.angle(np.exp(1j*(s[1:,2]-expected)))
                    require(abs(err).max()<1.e-10,'heading '+str(abs(err).max()))
                    ob=np.zeros((len(s)-1,5));ob[:,2:5]=s[1:,:3]
                    target=ds.reconstruct(s[1:,7:11],ob,goal,h,32,0,3.5,2)
                    if arm in ('common','remove'):
                        alt=ob.copy();alt[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
                        base=ds.common('common',s[1:,7:11],alt,goal,h) if arm=='common' else np.zeros_like(target)
                        for k in range(pos-1,len(target)):
                            target[k]=np.clip(base[k],target[k-1]-.12,target[k-1]+.12)
                    np.testing.assert_allclose(target,u[1:,-4:,2],rtol=0,atol=1.e-10)
                    result=measures(p[pos-1:],v[pos:])
                    a0=np.unwrap(yaw(p[pos-1:]));turn=np.rad2deg(a0-a0[0])
                    from_stop=np.rad2deg(np.unwrap(yaw(p))-yaw(p)[0])
                    xy=np.linalg.norm(p[:, :2]-p[0,:2],axis=1)*1000
                    rows.append(dict(site=site,case=case,arm=arm,source=item['source'],cut_ms=20*cut,mu=mu,
                        length_ms=length*20,peak_turn_deg=abs(turn).max(),end_turn_deg=turn[-1],
                        final_heading_error_deg=np.rad2deg(np.angle(np.exp(1j*(h-a0[-1])))),
                        max_rotation_from_stop_deg=abs(from_stop).max(),max_from_stop_mm=xy.max(),
                        peak_nm=abs(u[pos:,-4:,2]).max(),final_nm=abs(u[-1,-4:,2]).max(),
                        trajectory=hashlib.sha256(p.tobytes()).hexdigest(),**result))
                    for i in range(0,fork.LENGTH+1,5):
                        ix=pos-1+i
                        curves.append(dict(site=site,case=case,arm=arm,ms=i*20,
                            x_mm=1000*(p[ix,0]-p[pos-1,0]),y_mm=1000*(p[ix,1]-p[pos-1,1]),
                            delta_deg=turn[i],from_stop_mm=xy[ix],from_stop_deg=from_stop[ix],
                            speed_m_s=v[ix,0],spin_rad_s=v[ix,1],common_nm=u[ix,-4:,2].mean(),left_nm=u[ix,-4,2],right_nm=u[ix,-3,2]))
    require(len(rows)==36 and len(curves)==36*45,'coverage')
    return rows,curves

def main(src,out,dest):
    rows,curves=evaluate(src,out)
    dest.mkdir()
    csv_out(dest/'物理代价.csv',rows);csv_out(dest/'滑移曲线.csv',curves)
    print('distinct',len({r['trajectory'] for r in rows}))
    for r in rows:
        print(r['site'],r['case'],r['arm'],round(r['peak_mm'],2),round(r['peak_turn_deg'],3),round(r['max_rotation_from_stop_deg'],3),r['stable_ms'],round(r['final_nm'],3))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
