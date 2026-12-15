"""Read back pose, graph state and policy before comparing physical receipts."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from pathlib import Path
from . import missions as r,controller as c,branch,fit
from .branch import m,sim,require,read,csv_out,trials
from s2r_precision import arrival_score,verify

def replay(ob,requested,review,log,decisions,policy):
    n=len(ob)
    events={a['ms']:a for a in review['events']}
    task=review['tasks']
    actor=c.Terminal(policy)
    proposals=[]
    done=False
    idx=0
    changes=[]
    corrected=[]
    for k,v in enumerate(ob):
        f=int(v[1])
        e=events.get(k*20)
        if f!=idx or (e and e['status']=='ACCEPTED'):done=False
        idx=f
        _,goal,h,photo=task[idx]
        start=task[idx-1][1] if idx else review.get('initial_xy')
        allowed=bool(v[17])
        permit=allowed and not photo and not done
        x,y,theta=v[2:5]
        est=sim.instant(x,y,round(float(theta),5))
        require(sim.gc.heading(est)==theta,'heading sampling')
        raw=m.yaw.BASE(est,goal,h,permit)
        cmd=actor.tick(x,y,theta,goal,h,raw,permit)
        if log is not None:
            require(list(log[k])==[permit,actor.action,*raw,*cmd],'trigger or applied command '+str(k))
        if actor.decision:
            state,inside,gains=actor.decision
            proposals.append([k,int(inside),actor.action,*state,*gains])
        if cmd!=raw:
            a,_=m.yaw.geometry(est,goal,h)
            require(permit and raw[0]>0 and .04<a<.12 and cmd[:2]==raw[:2] and
                abs(cmd[2])<=.65 and abs(cmd[2]-raw[2])<=.14000000001,'intervention scope')
            changes.append(k)
        if any(cmd):cmd=sim.gc.variant.adjust('center',est,goal,h,start,cmd)
        done=allowed and (done or not any(cmd))
        corrected.append(cmd)
    require(np.array_equal(corrected,requested),'command equivalence')
    if log is not None:
        require(len(log)==n and np.array_equal(decisions,np.array(proposals).reshape(-1,18)),'action history')
    return proposals,changes

def locate(folder,entry):
    p=folder/'45/normal'/entry['row']['folder']
    return p,p/m.load(p/'result.json')['name']

def paths(root,prior,s,d):
    if d=='sr9' and r.cohort(s)!='novel':
        ref=prior/('新图/lens' if int(s[1:])>90 else '视场')
        a=m.load(ref/(s+'_sr9_normal.json'))['entry']
        return ref,a,True
    ref=root/'base'
    return ref,m.load(ref/f'{s}_{d}.json')['entry'],False

def single(job):
    root,prior,maps,cam,model,period,s,d,version=job
    old,archived,history=paths(root,prior,s,d)
    reuse=history and version=='base'
    folder=old if reuse else root/version
    if reuse:
        rec=archived
        item=None
    else:
        item=m.load(folder/f'{s}_{d}.json')
        rec=item['entry']
        require((s,d,version)==(item['site'],item['model'],item['method']),'identity')
    row=rec['row']
    require((row['site'],row['model'],row['surface'],row['case'])==(s,d,'DW','normal'),'fixed scenario')
    scene=maps[s]
    p,f=locate(folder,rec)
    with verify.calibration('lens'):
        info,acks,resets,photos=m.score.single((folder,maps,cam,45,rec,period))
    review=m.load(f/'review.json')
    review['initial_xy']=scene['start']
    arr=arrival_score.trace(p,f,version,row)
    log=decisions=None
    if not reuse:
        require(m.sha(p/'actions.npz')==item['actions'],'actions')
        with np.load(p/'actions.npz') as z:log=z['log'];decisions=z['decision']
    baseline=locate(old,archived)[1]
    with np.load(f/'trace.npz') as z:
        proposals,changes=replay(z['observations'],z['requested'],review,log,decisions,model if version=='policy' else None)
        digest=m.sha(f/'trace.npz')
        require(digest==row['trace'],'trace')
        k=changes[0] if changes else None
        if k is not None:
            with np.load(baseline/'trace.npz') as a:
                require(np.array_equal(a['warm'],z['warm']),'initial condition')
                for name in ['requested','command','observations','mit','plant','torques']:
                    n=k+(name=='observations')
                    require(np.array_equal(z[name][:n],a[name][:n]),'unpaired '+name)
                require(not np.array_equal(a['requested'][k],z['requested'][k]),'intervention')
        else:require(digest==archived['row']['trace'],'unexplained trajectory change')
        iq=z['mit']
        require(np.isfinite(iq).all() and iq.shape==(len(z['plant']),16,6),'mit')
        limit=np.max(abs(z['command']),axis=0)
        stamp=int(np.count_nonzero(z['observations'][:,17]))
        turns=[dict(k=int(a[0]),index=int(z['observations'][int(a[0]),1]),inside=int(a[1]),arm=int(a[2]),
            gain=a[13+int(a[2])],**dict(zip(c.LABELS,a[3:13]))) for a in proposals]
    relative=Path('视觉/停车定位01')/folder.relative_to(prior) if reuse else Path('视觉/到位策略01/闭环')/version
    info.update(reused=int(reuse),first_change_ms=20*k if k is not None else None,changes=len(changes),
        selected=sum(a['arm']!=0 for a in turns),choices=len(turns),active_ticks=stamp,
        max_fwd=limit[0],max_side=limit[1],max_yaw=limit[2],peak_yaw_deg=max((abs(a['physical_error_deg']) for a in arr),default=None),
        path=(relative/f.relative_to(folder)/'trace.npz').as_posix(),shape=scene['hash'])
    for group in ([info],acks,resets,photos,arr,turns):
        for q in group:q.update(site=s,model=d,method=version,cohort=r.cohort(s))
    return info,acks,resets,photos,arr,turns

def prepare(o,trained,src,complete):
    maps,model,meta=r.inputs(o,trained)
    design=m.load(src/'冻结.json')
    require(design['code']==r.files() and design['policy']==r.POLICY and design['training']==m.sha(trained/'冻结.json')
        and design['maps']==m.sha(src/'地图.json') and m.load(src/'地图.json')==maps and
        all(design[k]==v for k,v in meta.items()),'design')
    fresh=r.jobs(maps)
    require([list(a) for a in fresh]==design['jobs'],'grid')
    if complete:
        for a,(s,d,arm) in zip(m.load(src/'运行.json'),fresh,strict=True):
            require(a==m.load(src/arm/f'{s}_{d}.json'),'result')
    todo=sorted({(s,d) for s,d,_ in fresh})
    return [(src,o/'视觉/停车定位01',maps,o/'视觉/本台图像时序01',model,meta['noise_ticks'],s,d,k)
            for s,d in todo for k in ['base','policy']]

def main(o,trained,src,out,n):
    jobs=prepare(o,trained,src,True)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(single,jobs))
    require(len(rows)==212,'pairs')
    out.mkdir()
    for i,key in enumerate(('任务','回执','恢复','点检','到位','修正')):
        group=[q[0] for q in rows] if i==0 else [a for row in rows for a in row[i]]
        csv_out(out/(key+'.csv'),group)
        print(key,len(group),flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
