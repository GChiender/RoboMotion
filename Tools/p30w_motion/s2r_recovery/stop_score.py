"""Reconstruct position offsets and pulse independently; compare the preserved drift gate."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from s2r_arrival import pulse
from s2r_async.ground_score import yaw
from s2r_mission.branch import m,require,read,csv_out
from s2r_corridor.mount import mount
from s2r_precision.optics import camera
from . import stop_fork as fk,stop_watch

def shift(heading,target,arm,extended=False):
    """Vector reference independent of the simulated feedback implementation."""
    require(arm in fk.FINAL and len(heading)>150 and np.isfinite(heading).all(),'arm')
    out=np.zeros(len(heading))
    if arm=='pulse':return out
    d=np.angle(np.exp(1j*(heading[0]-heading)))
    e=np.angle(np.exp(1j*(target-heading)))
    value=np.where(d*e>0,np.sign(d)*np.maximum(0,np.minimum(abs(d),abs(e))-np.deg2rad(.75)),0)
    goal=np.clip(value*1.7,-.085,.085) if extended else np.clip(value*1.25,-.06,.06)
    if arm=='unwind':goal[142:]=0.
    for k in range(22,len(goal)):
        out[k]=np.clip(goal[k],out[k-1]-.002,out[k-1]+.002)
    return out

def contact(j,coefficient):
    """Ground constraint impulse resolved along inclined plane. +x downhill, +z up."""
    require(j.ndim==2 and j.shape[1]==3 and len(j)>0 and np.isfinite(j).all(),'impulse')
    x,y,z=j.sum(0)
    a=np.deg2rad(2.25)
    normal=x*np.sin(a)+z*np.cos(a)
    uphill=-x*np.cos(a)+z*np.sin(a)
    gravity=57.2697625*9.81*np.sin(a)*.020*len(j)
    require(normal>0 and np.hypot(uphill,y)<=coefficient*normal+1.e-6,'contact bounds')
    return dict(normal_Ns=normal,uphill_Ns=uphill,cap_Ns=coefficient*normal,
                gravity_Ns=gravity,unbalanced_Ns=gravity-uphill)

def score(job):
    root,folder,r,scene,old=job
    site=r['site'];p=root/folder/(site+'.npz')
    require(m.sha(p)==r['file'],'hash')
    cases,arms,length=fk.design('all' if folder=='扰动' else 'long')
    if folder=='延长':
        arms=['pulse','support']
        with np.load(root/'长停'/p.name) as original,np.load(p) as new:
            for key in original.files:
                if key.startswith('pulse_'):require(np.array_equal(original[key],new[key]),'extended baseline')
    pos=r['cut']-r['start']+1
    require(pos==33 and r['first']==r['start']+22,'time')
    rows=[];timeline=[]
    with np.load(p) as z,mount(45),camera():
        for arm in arms:
            for case,(mu,span) in cases.items():
                ident=dict(tape=folder,site=site,arm=arm,scenario=case)
                key=arm+'_'+case+'_'
                def load(field):
                    y=z[key+field]
                    require(len(y)==pos+length and np.isfinite(y).all(),'sample count')
                    require(np.array_equal(y[:pos],z[arm+'_dry_'+field][:pos]),'material time')
                    n=23+int(field in ('native','sensor'))
                    require(np.array_equal(y[:n],z['pulse_dry_'+field][:n]),'activation')
                    return y
                pose,sensor,mit,native,force,hip,fr,v,effort,load_n=map(load,
                    ('pose','sensor','mit','native','impulse','hips','mu','peak','effort','load'))
                require(not sensor[1:,-3:].any() and not mit[1:,-4:,[0,1,3]].any(),'motion')
                require(np.allclose(sensor[1:,:2],np.round(pose[:-1,:2],6),atol=1.e-10,rtol=0) and
                    np.max(abs(np.angle(np.exp(1j*(sensor[1:,2]-np.round(yaw(pose[:-1]),5))))))<1.e-10,'observations')
                if span:
                    actual=fr[pos:pos+span]
                    require(np.any(actual>0) and np.all(actual[actual>0]==mu),'friction')
                    metrics=contact(force[pos:pos+span],mu)
                else:metrics={k:None for k in ['normal_Ns','uphill_Ns','cap_Ns','gravity_Ns','unbalanced_Ns']}
                ob=np.zeros((len(sensor)-1,5))
                ob[:,2:]=sensor[1:,:3]
                h=r['heading']
                require(pulse.start(ob[:,4],h)==22,'trigger')
                expected=pulse.reconstruct(sensor[1:,7:11],ob,np.array(r['goal']),h)
                offset=shift(ob[:,4],h,arm,folder=='延长')
                require(abs(offset).max()<=(.085 if folder=='延长' else .06) and abs(np.diff(offset)).max()<=.00200001,'offset')
                require(abs(np.diff(expected,axis=0)).max()<=.12000001 and abs(expected).max()<=1.20000001,'pulse')
                held=native[1:].copy()
                held[:,:4,0]+=offset[:,None]*np.array([-1,-1,1,1])
                held[:,-4:,2]=expected
                np.testing.assert_allclose(held,mit[1:],rtol=0,atol=1e-10)
                scans=stop_watch.evaluate(scene,pose,r['start'],r['goal'],h)
                last=scans[-1];alarm=last['fault']
                if arm=='pulse' and folder=='扰动' and case in ('mu04','dry','mu02'):
                    ref=old[(site,case)]
                    require(ref['fault']==alarm and (alarm=='none' or int(ref['fault_at'])==last['depart_ms']),'alarm clock')
                    require(abs(float(ref['observed_deg'])-last['yaw_upper_deg'])<1.e-10,'margin')
                timeline.extend({**ident,**s} for s in scans)
                motion=np.linalg.norm(pose[pos:,:2]-pose[pos-1,:2],axis=1)*1000
                enddist=np.linalg.norm(pose[-25:,:2]-np.array(r['goal']),axis=1).max()*1000
                endangle=np.degrees(abs(np.angle(np.exp(1j*(yaw(pose[-25:])-h))))).max()
                speed,spin=v[-25:].max(0)
                settled=speed<=.01 and spin<=.05
                accepted=(alarm=='none' and last['target_allowed'] and settled and enddist<=80 and endangle<=5 and not effort[1:,2].any())
                rows.append(dict(**ident,mu=mu,ms=20*span,zero_ms=(len(pose)-1)*20,alarm=alarm,
                  alarm_ms=last['depart_ms'] if alarm!='none' else None,
                  peak_drift_mm=max(u['drift_mm'] for u in scans),
                  peak_drift_deg=max(u['yaw_upper_deg'] for u in scans),
                  peak_mm=motion.max(),end_position_mm=enddist,end_heading_deg=endangle,
                  tail_m_s=speed,tail_rad_s=spin,settled=int(settled),allowed_last=last['target_allowed'],
                  accepted=int(accepted),peak_target_rad=abs(offset).max(),final_target_rad=offset[-1],
                  peak_hip_rad=hip[1:,0].max(),peak_hip_nm=hip[1:,1].max(),peak_wheel_nm=effort[1:,0].max(),
                  peak_normal_n=load_n[1:].max(),**metrics))
    return rows,timeline

def run(src,root,dest):
    maps=m.load(src/'drift/early/K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    old={(s['site'],s['case']):s for s in read(src/'stress/watch/复核.csv') if s['trial']=='pulse' and s['arm']=='active'}
    jobs=[]
    for sub,mode in [('扰动','all'),('长停','long'),('延长','long')]:
        plan=m.load(root/sub/'plan.json');cases,arms,length=fk.design(mode)
        if sub=='延长':
            from . import stop_extension
            version=m.load(root/sub/'版本.json')
            require(version==dict(code=m.sha(Path(stop_extension.__file__)),plan=m.sha(fk.ROOT/'正式/延长设计.md')),'extension')
            arms=['pulse','support']
        require(plan['arms']==list(arms) and plan['length']==length and plan['cases']=={k:list(v) for k,v in cases.items()}
                and plan['source']==m.sha(src/'SHA256SUMS'),'design')
        for path in [Path(fk.__file__),Path(fk.stop_posture.__file__),Path(fk.stop_hold.__file__),Path(pulse.__file__),
                     Path(fk.g.hold_plant.__file__),Path(fk.branch.__file__),fk.ROOT/'plan.md']:
            require(plan['files'][path.name]==m.sha(path),'input '+str(path))
        for r in m.load(root/sub/'index.json'):
            jobs.append((root,sub,r,maps[r['site']],old))
    with ProcessPoolExecutor(6) as pool:out=list(pool.map(score,jobs))
    rows=[r for a,_ in out for r in a];timeline=[r for _,a in out for r in a]
    require(len(rows)==len(set((r['site'],r['tape'],r['arm'],r['scenario']) for r in rows))==87,'inventory')
    dest.mkdir()
    csv_out(dest/'分支.csv',rows)
    csv_out(dest/'深度.csv',timeline)
    for label in ['长停','延长']+list(fk.CASES):
        for arm in fk.FINAL:
            part=[r for r in rows if r['arm']==arm and (r['tape'] if r['tape']!='扰动' else r['scenario'])==label]
            if not part:continue
            print(label,arm,sum(x['accepted'] for x in part),[(x['site'],round(x['peak_mm'],1),round(x['peak_drift_deg'],3),x['alarm']) for x in part])

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
