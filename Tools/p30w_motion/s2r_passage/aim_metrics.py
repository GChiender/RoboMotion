"""Reconstruct inputs independently from the pre-adjustment commands and observed pose."""
from pathlib import Path
import sys,math
import numpy as np
from .aim_run import read,load,write,sha,require,sim,BASE,DEV,ALL
from s2r_refuge.audit import save
from s2r_async.ground_score import yaw
from s2r_drift.audit import watch
from s2r_precision import matrix

def watch_limit(path,scene,zero,end):
    mon=load(path/'monitor.json')
    require(sha(path/'monitor.npz')==mon['monitor'],'monitor fingerprint')
    with np.load(path/'monitor.npz') as z:
        depth=z['depth'];meta=z['stamps']
    start=(zero+1)*20
    stop=end*20
    ids=np.flatnonzero((meta[:,1]>=start)&(meta[:,0]<=stop))
    require(len(ids)>0 and meta[ids[0],1]==start,'first independent pose')
    gate=watch.GeometryGate(scene)
    def fit(i):
        t,at,*prior_pose=meta[i]
        require(t==at+100,'stamp')
        frame=dict(calibration=matrix.optics.CAL,stamp_ms=int(at),depth_mm=depth[i])
        value=watch.observe(int(t),gate,frame,prior_pose)[2]
        return value['yaw_rad'],value['yaw_pad_deg']
    theta,pad=fit(ids[0])
    theta2,pad2=fit(ids[-1])
    d=abs(math.degrees(math.remainder(theta2-theta,math.tau)))
    total=d+pad+pad2
    flag=bool(mon['alarm']=='rotation' and start<=mon['first_alarm']<=stop)
    require(flag==(total>5),'rotation trigger')
    return dict(watch_initial_stamp_ms=start,watch_last_stamp_ms=int(meta[ids[-1],1]),
                watch_last_ms=int(meta[ids[-1],0]),watch_delta_deg=d,watch_pad_deg=pad+pad2,
                watch_bound_deg=total,watch_trip=int(flag))


def expected(r,doc,obs,policy):
    """No calls to aim.adjust or aim.solve. Retain the frozen center and initial speed bounds."""
    tasks=doc['tasks']
    n=len(obs)
    require(policy.shape==(n,8),'commands')
    planned=np.asarray([v[1] for v in tasks])
    k=obs[:,1].astype(int)
    delta=planned[k]-obs[:,2:4]
    angles=np.asarray([v[2] for v in tasks])[k]
    dx=delta[:,0];dy=delta[:,1]
    along=dx*np.cos(angles)+dy*np.sin(angles)
    side=dy*np.cos(angles)-dx*np.sin(angles)
    eligible=np.asarray([bool(i==len(tasks)-1 or tasks[i+1][3]) for i in range(len(tasks))])[k]
    centered=policy[:,5:].copy()
    used=np.flatnonzero((centered[:,0]==0)&(centered[:,1]==0)&(abs(centered[:,2])>.4))
    for i in used:
        start=tasks[k[i]-1][1] if k[i] else [1.2,4.]
        x,y,h=obs[i,2:5]
        centered[i]=sim.gc.variant.adjust('center',sim.instant(x,y,round(float(h),5)),tasks[k[i]][1],angles[i],start,centered[i])
    before=centered.copy()
    v=np.clip((.18-along)/.06,0,1)*np.clip((np.abs(side)-.014)/.005,0,1)
    v[(centered[:,0]<=0)|(~eligible)|(along<=0)]=0
    if r['mode'] in ('cap','mix'):
        centered[:,0]-=v*np.maximum(0,centered[:,0]-.1)
    if r['mode'] in ('yaw','mix'):
        centered[:,2]=np.clip(centered[:,2]+np.sign(side)*.12*v,-.65,.65)
    starts=np.asarray([[1.2,4.],*planned[:-1]])[k]
    idx=(np.all(starts==[1.2,4.],axis=1))&(np.linalg.norm(obs[:,2:4]-starts,axis=1)<=.400000000001)
    idx &= np.linalg.norm(centered[:,:2],axis=1)>.1
    for a in (centered,before):a[idx,:2]*=.1/np.linalg.norm(a[idx,:2],axis=1)[:,None]
    changed=np.flatnonzero(np.any(centered!=before,axis=1))
    require(np.all((obs[changed,17]==1)&(policy[changed,0]==1)&(before[changed,0]>0)&(centered[changed,0]>0)),'scope')
    require(np.all(centered[obs[:,17]==0]==0) and np.all(centered[policy[:,0]==0]==0),'unauthorized')
    return changed,centered,before,along,side

def audit(path,r,scene):
    site=r['site']
    doc=load(path.with_name('review.json'))
    with np.load(path) as z:
        obs=z['observations'];cmd=z['command'];req=z['requested'];body=np.vstack([z['warm'][-1],z['plant'][:,:13]])
    m=next(x for x in path.parents if x.name=='alert')
    with np.load(m/(site+'.npz')) as z:log=z['log']
    changed,est,before,along,side=expected(r,doc,obs,log)
    np.testing.assert_allclose(est,req,rtol=0,atol=1e-11)
    prior=np.vstack((np.zeros((1,3)),cmd[:-1]))
    np.testing.assert_allclose(cmd,prior+np.clip(req-prior,[-.02,-.02,-.04],[.02,.02,.04]),rtol=0,atol=1e-12)
    require(sha(path)==r['trace'] and int(r['primary_steps'])==len(obs),'identity')
    result=[]
    angles=yaw(body)
    for i,(station,point,h,inspect) in enumerate(doc['tasks']):
        if inspect or not (i==len(doc['tasks'])-1 or doc['tasks'][i+1][3]):continue
        ids=np.flatnonzero(obs[:,1]==i)
        if not len(ids):continue
        index=np.flatnonzero((obs[:,1]==i)&(req[:,0]>0))
        if not len(index):continue
        tag=changed[obs[changed,1]==i]
        j=index[-1]
        end=ids[-1]
        if i+1<len(doc['tasks']) and doc['tasks'][i+1][3]:
            held=np.flatnonzero(obs[:,1]==i+1)
            if len(held):end=held[-1]
        p=j+1
        require(not req[p:end+1].any(),'new command during stop')
        zeros=np.flatnonzero(np.max(np.abs(cmd[p:end+1]),axis=1)<=1e-10)
        require(len(zeros)>0,'no zero')
        z=p+zeros[0]
        require(not cmd[z:end+1].any(),'motion after stop')
        def error(theta):return math.degrees((h-theta+math.pi)%(2*math.pi)-math.pi)
        with matrix.scenario("lens"):
            measured=watch_limit(path.parent.parent,scene,z,end) if site in DEV else {}
        result.append(dict(**measured,stage=r['stage'],site=site,mode=r['mode'],kind=r['kind'],step=i+1,terminal=station+1,
               trace=r['trace'],adjusted=len(tag),first_ms=int(tag[0])*20 if len(tag) else None,
               max_dx=float(np.max(abs(req[ids,0]-before[ids,0]))),max_dw=float(np.max(abs(req[ids,2]-before[ids,2]))),
               side_mm=side[j]*1000,along_mm=along[j]*1000,request_ms=p*20,zero_ms=int(z)*20,
               last_ms=int(end)*20,error_req_deg=error(obs[p,4]),error_zero_deg=error(obs[z,4]),
               last_deg=error(obs[end,4]),physical_zero_deg=error(angles[z]),physical_last_deg=error(angles[end]),
               drift_deg=error(angles[end])-error(angles[z]),zero_window_ms=int(end-z)*20))
    require(sum(r['adjusted'] for r in result)==len(changed),'accounting')
    return result

def process(root,out,parts):
    rows=[];samples=[]
    maps=load(BASE/'巡检/设计.json')['maps']
    for stage in parts:
        folder=root/'延长' if stage=='extended' else root
        for r in read(root/(stage+'任务.csv')):
            data=audit(folder/r['source'],r,maps[r['site']])
            rows.extend(data);samples.append(int(r['primary_steps']))
    print('reconstructed',len(samples),sum(samples),len(rows),sum(r['adjusted'] for r in rows))
    save(out,'终段检查',rows)

if __name__=='__main__':process(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or ('dev','test','extended'))
