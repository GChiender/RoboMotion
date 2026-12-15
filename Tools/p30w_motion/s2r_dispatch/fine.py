"""Replay 0.5 ms physics across completed actions. No network and no task approval."""
import math,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
import mujoco as mj
from s2r_initial.sites_run import offline
from s2r_jointloop.mission import setup,sha,require,write
from s2r_contact.catalog import load,csv_out


def valid(err,metrics):
    return (0<=err<=1.e-7 and len(metrics)==4 and all(0<=x<=m for x,m in zip(metrics,(.08,5.,.01,.05))))


def segment(w,plant,z,mit,t,width,goal):
    d,m=w.data,w.model
    j=t//20
    first=j-width-5
    require(first>=2 and j<=len(z) and t%20==0,'window')
    mj.mj_resetData(m,d)
    q,v=d.qpos,d.qvel
    q[:7],v[:6],q[w.qi],v[w.vi]=np.split(z[first-1],[7,13,29])
    d.time=(first+160)*.02
    mj.mj_forward(m,d)
    states=np.empty((width*40+1,13))
    largest=prior=0.
    anchors=[]
    k=0
    for index in range(first,j):
        w.previous=mit[index-1]
        for active,lo,hi in plant.intervals(w,mit[index]):
            pos,vel,ff,kp,kd,cap=active.T
            lim=np.minimum(cap,w.limit)
            for _ in range(lo,hi):
                tau=ff+kp*(pos-q[w.qi])+kd*(vel-v[w.vi])
                d.ctrl[w.ai]=np.clip(tau,-lim,lim)
                mj.mj_step(m,d)
                if index>=first+5:
                    states[k,:7],states[k,7:]=q[:7],v[:6]
                    k+=1
        error=np.max(abs(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]]-z[index]))
        if index>=first+4:
            if k==0:
                states[0,:7],states[0,7:]=q[:7],v[:6]
                k=1
            largest=max(largest,error)
            anchors.append(error)
        else:prior=max(prior,error)
    require(k==len(states) and np.isfinite(states).all() and len(anchors)==width+1
            and not any(warn.number for warn in d.warning),'physics')
    v=np.hypot(states[:,7],states[:,8])
    g=abs(states[:,12])
    if goal is not None:
        x,y,h=goal
        a,b,c,d=states[:,3:7].T
        yaw=np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))
        angle=abs(np.degrees((yaw-h+np.pi)%(2*np.pi)-np.pi))
        delta=np.hypot(states[:,0]-x,states[:,1]-y)
    else:
        delta=angle=np.zeros(len(g))
    peaks=[float(max(vs)) for vs in [delta,angle,v,g]]
    sampled=[float(max(vs[::40])) for vs in [delta,angle,v,g]]
    return dict(ms=t,points=k,warm_error=prior,max_error=largest,matched=int(largest<=1.e-7),
                max_m=peaks[0] if goal else '',max_deg=peaks[1] if goal else '',
                max_v=peaks[2],max_g=peaks[3],v_offset_ms=(int(np.argmax(v))-k+1)*.5,
                g_offset_ms=(int(np.argmax(g))-k+1)*.5,sample_v=sampled[2],sample_g=sampled[3],
                sample_ok=int(valid(largest,sampled)),all_ok=int(valid(largest,peaks)))


def simulate(job):
    folder,scene,output=job
    case=load(folder/'case.json')
    trace=folder/case['name']
    require(sha(trace/'trace.npz')==case['npz'] and sha(trace/'review.json')==case['decision'],'input')
    review=load(trace/'review.json')
    with np.load(trace/'trace.npz') as f:
        z,mit=f['plant'],f['mit']
    w,probe=setup(scene,'flat',case['model'])
    require(not probe.band and w.model.opt.timestep==.0005 and w.period==40,'physical settings')
    tests=[]
    events=[(r['ms'],r['index']) for r in review['replies'] if r['accepted']]
    events+=[(t,-1) for _,t,_ in review['restarts']]
    for t,i in sorted(events):
        goal=None
        if i>=0:
            _,xy,h,_=review['tasks'][i]
            goal=(*xy,h)
        result=segment(w,probe,z,mit,t,25 if goal else 125,goal)
        tests.append(dict(site=case['site'],model=case['model'],mode=case['mode'],index=i,
                      trace=case['npz'],kind='receipt' if goal else 'resume',**result))
    write(output,dict(folder=folder.name,trace=case['npz'],rows=tests))
    print(folder.name,len(tests),sum(r['all_ok'] for r in tests),max([r['max_error'] for r in tests] or [-1]),flush=True)
    return tests


def main(maps,source,dest,workers,*ids):
    offline()
    data=load(maps)
    config=load(source/'design.json')
    require(config['maps']==sha(maps),'maps')
    pending=[]
    dest.mkdir()
    for site,model,mode,case in config['inputs']:
        if (ids and site not in ids) or mode!='hybrid':continue
        folder=source/('_'.join((site,model,mode,case)))
        job=(folder,dict(data[site],id=site,name=data[site]['label']),dest/(folder.name+'.json'))
        pending.append(job)
    require(pending,'empty run')
    found=[]
    deadline=time.monotonic()+1800
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running=set()
        while pending or running:
            require(time.monotonic()<deadline,'input deadline')
            for job in list(pending):
                p=job[0]/'case.json'
                if not p.exists() or time.time()-p.stat().st_mtime<1:continue
                running.add(pool.submit(simulate,job))
                pending.remove(job)
            if running:
                done,running=wait(running,return_when=FIRST_COMPLETED,timeout=2)
                for task in done:found.extend(task.result())
            elif pending:time.sleep(2)
    csv_out(dest/'全部.csv',sorted(found,key=lambda r:(r['site'],r['model'],r['ms'])))


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]),*sys.argv[5:])
