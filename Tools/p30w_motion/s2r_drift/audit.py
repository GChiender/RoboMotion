"""Reconstruct simulation decisions from deliveries, physical traces and original targets."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_dispatch import audit as prior
from s2r_async import assess,ground_score
from s2r_dispatch.collate import read,csv_out
from s2r_handoff import score
from . import run,inertial,recheck
from .run import watch,load,require,sha,g,sim

KEY=('site','surface','model','case','variant')


def verify_measures(path,it,timeline,zero,group):
    require(sha(path/'inertial.npz')==it['digest'],'inertial file')
    with np.load(path/'inertial.npz') as z:a=z['measure']
    require(np.array_equal(a[:,0],timeline[:,0]),'clock')
    x=a[:,2:4]+a[:,5:7]
    x[:,0]+=a[:,7]
    delta=0.
    states=a[:,1]>0
    if group=='持续检查':
        require(sha(path/'watch.npz')==it['gate'],'calibration file')
        with np.load(path/'watch.npz') as z:b=z['record']
        require(np.array_equal(b[:,0],a[:,0]) and np.array_equal(b[:,1],zero),'clock')
        pre=(a[:,0]>=-1000)&(a[:,0]<0)&zero
        if pre.sum()!=50 or states[pre].sum()<20:
            # The preflight veto can remove the stationary proof before the IMU arms.
            # This is never evidence of a successful slip detection.
            require(it['ms']==0 and np.array_equal(a[:,9],a[:,0]>=0)
                    and np.all(a[:,8]==-1) and not b[:,2].any() and not b[:,4:6].any()
                    and np.array_equal(b[:,3],np.cumsum(states & pre)), 'warmup refusal')
            return 0
        delta=x[pre].mean(0)
        require(np.max(abs(b[a[:,0]>=0,4:6]-delta))<1.e-12,'offset')
        recent=np.maximum.accumulate(np.where(~zero,np.arange(len(a)),-1))
        seen=np.maximum.accumulate(np.where(states&(a[:,0]>=0),np.arange(len(a)),-1))
        states=seen>recent
        require(np.array_equal(b[a[:,9]==0,2],states[a[:,9]==0]),'armed')
    dv=np.linalg.norm(np.lib.stride_tricks.sliding_window_view(x-delta,20,axis=0).sum(-1),axis=1)*.02
    ready=np.lib.stride_tricks.sliding_window_view(states,20).all(1)
    hits=np.flatnonzero(ready&(dv>.020))
    alarm=int(a[hits[0]+19,0]) if len(hits) else None
    require(alarm==it['ms'],'inertial decision')
    return alarm


def check(job):
    root,sites,cam,part,rec=job
    s1=part=='联调'
    r=rec if s1 else rec['row']
    key={k:r[k] for k in KEY}
    variant=r['variant']
    condition=r['case'] if s1 else rec['trial']
    key.update(part=part,scenario=condition)
    f=(root if s1 else root/condition)/r['folder']
    require(sha(f/'monitor.npz')==r['monitor'] and sha(f/'result.json')==r['source'] and
            load(f/'monitor.json')==r,'linked run')
    h=load(f/'result.json')
    layout=sites[r['site']]
    base=f/h['name']
    for path,field in [(base/'trace.npz','npz'),(base/'review.json','decision'),(f/'hold.npz','proof_sha'),
                       (f/'ranges.npz','ranges'),(f/'async.npz','additional'),(f/'panel.jsonl','panel')]:
        require(sha(path)==h[field],field)
    review=load(base/'review.json')
    tasks=sim.gc.plan(layout)[1]
    require(h['map_sha']==layout['hash'] and [list(x) for x in tasks]==review['tasks'],'layout')
    ev=review['events']
    veto=next((e['ms'] for e in ev if e['status']=='REVIEW'),None)
    with np.load(f/'monitor.npz') as z:
        depth,stamps,ticks,arms=(z[k] for k in ('depth','stamps','ticks','anchors'))
    with np.load(f/'ranges.npz') as z:
        samples=z['samples']
        require(prior.tracecheck(samples,'normal'),'range order')
    recent=samples[6:]
    with np.load(base/'trace.npz') as z,np.load(f/'hold.npz') as data:
        ob=assess.decisions(z,f,h['profile'],cam,h['case'])
        geom=prior.check_geometry(layout,review,z)
        cmd=z['command']
        target=z['requested']
        body=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        mit=z['mit']
        tq=z['torques']
        n=len(ob)
        clock=data['clock']
        peak=data['peak_xy'][160:]
        spin=data['peak_spin'][160:]
        require(h['ms']==n*20 and len(recent)==n+1 and
                (ob[:,17]<=recent[:-1,5]).all() and (ob[:,10]==recent[:-1,2]).all(),'range')
        require(not review['issue'] and not review['hit'] and not review['unqualified'],'simulation issue')
        steps=[]
        proposals=[e for e in ev if e['status']=='ACCEPTED']
        done=[e for e in ev if e['status'] in ('COMPLETED','STEP_DONE')]
        require(len(done)==h['acks']==r['steps'],'count')
        for k,(a,e) in enumerate(zip(review['replies'],done,strict=True)):
            t=a['ms']
            station,xy,yaw,inspect=tasks[k]
            require(a['index']==k and a['accepted'] and a['id']==proposals[k]['action_id']==e['old_action']
                and t==e['ms'] and e['proof']=='fresh' and e['current_clear'] and recent[t//20,5]
                and geom[t]['goal']==[*xy,yaw] and geom[t]['result']['safe_to_continue'],'receipt')
            block=data['ms_'+str(t)]
            require(len(block)==1001 and np.array_equal(block[::40],body[t//20-25:t//20+1]),'truth')
            steps.append(dict(**key,ms=t,index=k,**ground_score.check(block,t,(xy,yaw))))
        for j,c in enumerate(review['checks']):
            p=base/('station%d.png'%c['station'])
            with prior.Image.open(p) as image:label=sim.gc.classify(image)
            require(sha(p)==h['lights'][j] and label==c['predicted']==c['expected']=='normal'
                    and c['action_id'] in {a['id'] for a in review['replies']},'panel')
        resets=[]
        for a,t,b in review['restarts']:
            j=t//20
            event=next(v for v in ev if v['ms']==t)
            block=data['ms_'+str(t)]
            require(len(block)==5001 and np.array_equal(block[::40],body[j-125:j+1]),'recovery')
            require(event['proof']=='relocalized' and 'RESUME' in event['effects'] and t-b>=2000 and
                    geom[t]['result']['safe_to_continue'] and recent[j-100:j+1,5].all() and
                    not ob[j-100:j+1,11].any() and ob[j-100:j+1,6].all(),'release conditions')
            resets.append(dict(**key,ms=t,clear_ms=t-b,**ground_score.check(block,t,None)))
    zero=np.r_[np.ones(160,bool),np.max(abs(cmd),1)<=1.e-10]
    require(np.array_equal(ticks[:,0],np.arange(-159,n+1)*20) and np.array_equal(zero,ticks[:,1]),'clock')
    bad=(abs(clock[80:,1:5]).max(1)>=12.49)&zero[80:]
    cap=np.zeros(len(bad),bool)
    if variant=='bounded':
        released=np.maximum.accumulate(np.where(~zero[80:],np.arange(len(bad)),-1))
        cap=np.maximum.accumulate(np.where(bad,np.arange(len(bad)),-1))>released
    require(np.array_equal(cap,arms[:,1]) and not arms[cap,2].any() and
          not mit[cap[80:],-4:,3].any() and not mit[cap[80:],-4:,0].any(),'invalid reference')
    if variant!='bounded':
        with np.load(base/'trace.npz') as z,np.load(f/'hold.npz') as d:score.verify_brake(h,z,d)
    # Rebuild all channels from delivered depth. No synthetic vehicle coordinates in the monitor.
    local=watch.Watch()
    align=watch.GeometryGate(layout)
    index=0
    for t,z,alarm,*_ in ticks:
        pair=None
        if index<len(stamps) and stamps[index,0]==t:
            _,source,*prior_pose=stamps[index]
            frame=dict(calibration=prior.CALIBRATION,stamp_ms=int(source),depth_mm=depth[index])
            pair=watch.observe(int(t),align,frame,prior_pose)
            index+=1
        status=local.update(int(t),bool(z),pair)
        require(bool(status)==bool(alarm),'monitor replay')
        if status:
            require(status==r['alarm'] and t==r['first_alarm'],'monitor timing')
            break
    require(index==len(depth)==len(stamps),'unread')
    ia=None if s1 else verify_measures(f,rec,ticks,zero,part)
    triggered=r['first_alarm'] if variant!='shadow' else None
    first=min((t for t in (ia,triggered) if t is not None),default=None)
    if first is not None:require(veto is not None and veto<=max(first,0),'veto timing')
    if veto is not None:
        require(not target[veto//20:].any() and not ob[veto//20:,17].any() and all(
            e['status']=='REVIEW' and not e['permit'] and 'STOP' in e['effects'] and 'ALERT' in e['effects']
            for e in ev if e['ms']>=veto),'after veto')
    t=r['onset']
    release=r['release']
    if t is not None:
        require([e['ms'] for e in ev if 'RESUME' in e['effects']]==([release] if release is not None else []),'restart')
    motion=bool(t is not None and r['case'] in run.MATERIAL)
    delta=millis=exceed=alarm_dist=release_dist=maximum=after=None
    if motion:
        tic=t//20
        d=1000*np.linalg.norm(body[tic:,:2]-body[tic,:2],axis=1)
        maximum=d.max()
        crossings=np.flatnonzero(d>80)
        if len(crossings):exceed=int(crossings[0])*20
        if first is not None:
            delta=first-t
            alarm_dist=d[delta//20] if delta>=0 else None
        if release is not None:
            release_dist=d[(release-t)//20]
            after=int(np.any(abs(cmd[release//20])>1.e-10))
        millis=int((ticks[:,4]>0).sum())*20
    complete=int(h['end']=='complete' and len(steps)==len(tasks) and len(review['checks'])==3 and
              len(resets)==1 and all(v['strict'] for v in steps+resets) and not tq[:,2].any())
    info=dict(**key,reason=h['end'],attempts=len(proposals),end_ms=n*20,onset=t,material_ms=millis,
        drift_alarm=r['first_alarm'],imu_alarm=ia,review_ms=veto,restart=release,first80_ms=exceed,
        lag_ms=delta,peak_mm=maximum,alarm_mm=alarm_dist,restart_mm=release_dist,move_after=after,
        limited_ticks=int(cap.sum()),hold_ticks=int((arms[:,2]>0).sum()),steps=len(steps),resumes=len(resets),
        invalid_steps=sum(not v['strict'] for v in steps),invalid_restarts=sum(not v['strict'] for v in resets),
        completed=complete,over_steps=int(tq[:,2].sum()),observations=len(depth),speed_final_mm_s=peak[-25:].max()*1000,
        spin_final=spin[-25:].max(),trace=h['npz'],source=r['folder'])
    return info,steps,resets


def main(folder,cam,src):
    g.d.offline()
    sites=load(src/'全部地图.json')
    runs=[]
    for part,expected in [('联调',184),('惯性',44),('持续检查',66)]:
        items=load(folder/part/'结果.json')
        design=load(folder/part/'冻结.json')
        require(len(items)==len(design['grid'])==expected,'matrix')
        for r,v in zip(items,design['grid'],strict=True):
            actual=[r[k] for k in KEY] if part=='联调' else [r['row'][k] for k in KEY[:3]]+[r['trial']]
            require(actual==v,'experiment')
        runs.extend((folder/part,sites,cam,part,r) for r in items)
    with ProcessPoolExecutor(12) as pool:
        data=list(pool.map(check,runs))
    for i,name in enumerate(['任务','回执','恢复']):
        rows=[r[0] for r in data] if i==0 else [p for r in data for p in r[i]]
        csv_out(folder/(name+'.csv'),rows)
        print(name,len(rows))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
