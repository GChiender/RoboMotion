"""Reconstruct stop events from saved observations without calling either new controller."""
import math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_horizon import trials as t
from s2r_mission.branch import m,require,csv_out,read
from s2r_precision import verify as prior
from s2r_precision.measure import holds


def target(mode,wheel,ob,goal,h):
    """One clipped stop. Input is only the reported wheel velocity and pose history."""
    n=len(ob)
    vel=wheel@np.array([[1,-1],[1,1],[1,-1],[1,1]])*.25
    sums=np.zeros((n,2))
    if n>5:sums[5:]=np.cumsum((vel[5:]+vel[4:-1])*.010,axis=0)
    if mode=='base':return np.zeros_like(wheel)
    if mode in ('roll','yaw','both'):
        enable=(np.abs(sums)*[.108,.432]>=[.006,np.deg2rad(.6)])&[mode!='yaw',mode!='roll']
        clock=np.arange(n)[:,None]
        last=np.maximum.accumulate(np.where(enable,-1,clock),axis=0)
        value=-(8*sums+6*vel)*np.minimum(10,clock-last)/10.
    else:
        require(mode in ('late','common'),'mode')
        err=(h-ob[:,4]+np.pi)%(2*np.pi)-np.pi
        near=abs(err[0])<=np.pi/60 and np.linalg.norm(goal-ob[0,2:4])<=.07
        turn=(mode=='late')&near&np.maximum.accumulate(abs(err)>np.deg2rad(4.1))
        distance=np.linalg.norm(ob[:,2:4]-ob[0,2:4],axis=1)
        push=np.maximum.accumulate(distance>.035)
        value=np.column_stack([-(8*sums[:,0]+6*vel[:,0])*push,
              32*np.sign(err)*np.maximum(abs(err)-np.pi/60,0)*turn])
    cmd=np.clip(value@np.array([[1,1,1,1],[-1,1,-1,1]]),-1.2,1.2)
    if mode in ('late','common'):
        for j in range(1,n):
            cmd[j]=np.minimum(cmd[j-1]+.12,np.maximum(cmd[j-1]-.12,cmd[j]))
    return cmd


def controls(case,arm,meta):
    info=m.load(case/'result.json');tr=case/info['name']
    tasks=m.load(tr/'review.json')['tasks']
    with np.load(tr/'trace.npz') as z,np.load(case/'hold.npz') as h,np.load(case/'monitor.npz') as mon:
        timeline=h['clock'][160:]
        zero=mon['anchors'][80:,0].astype(bool)
        cap=mon['anchors'][80:,1].astype(bool)
        cmd=z['command'];ob=z['observations'];u=z['mit'][:,-4:]
        require(np.array_equal(zero,np.max(abs(cmd),axis=1)<=1.e-10),'zero')
        require(np.array_equal(timeline[:,0],ob[:,0]),'tick')
        require((cap<=zero).all() and not u[cap,:,:2].any() and not u[cap,:,3].any(),'no wheel position')
        require(not u[zero&~cap,:,2].any(),'untouched')
        drift=holds(ob[:,0],zero.astype(int),z['plant'][:,:7])
        expected=np.zeros((len(u),4))
        start_end=np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2)
        for i,j in start_end:
            _,xy,heading,_=tasks[int(ob[i,1])]
            expected[i:j]=target(arm,timeline[i:j,5:9],ob[i:j],np.array(xy),heading)
        np.testing.assert_allclose(expected[cap],u[cap,:,2],rtol=0.,atol=1.e-11)
        activity=np.flatnonzero(abs(expected).max(axis=1)>1.e-12)
        require((abs(expected)<=1.20000001).all() and cap[activity].all(),'effort cap')
        for row in drift:
            a=row['start']//20;b=row['last']//20+1
            sl=activity[(activity>=a)&(activity<b)]
            row.update(**meta,tick=a,task=int(ob[a,1]),clipped=int(cap[a:b].any()),active=len(sl),
              first_ms=int((sl[0]-a)*20) if len(sl) else None,peak_nm=float(abs(expected[a:b]).max()))
        return drift,dict(active=len(activity),applied_ms=int(activity[0]*20) if len(activity) else None,
            peak_nm=float(abs(expected).max()),episodes=len(drift),
            peak_mm_raw=max(v['peak_mm'] for v in drift),peak_deg_raw=max(v['peak_deg'] for v in drift),
            over_episodes=sum(r['first_over'] is not None for r in drift))


def verify(job):
    o,dest,label,maps,period,item=job
    s,model,arm,case=[item[k] for k in ('site','model','arm','case')]
    base=dest/label/arm
    rec=item['entry']
    f=base/'45'/case/rec['row']['folder']
    path=f/m.load(f/'result.json')['name']/'trace.npz'
    with prior.calibration('lens'):
        if case=='normal':
            info,steps,restarts,checks=m.score.single((base,maps,o/t.CAM,45,rec,period))
        else:
            with prior.mount.mount(45):
                info,steps,restarts=prior.records.check((base/'45',maps,o/t.CAM,'持续检查',rec))
            checks=[]
            info.update(deg=45,weak=None,last_reason=None,alarm_source=None,zero_start=None,true_deg=None,
                terminal_deg=None,true_mm=None,terminal_mm=None,alarm_bound_deg=None,layout=maps[s]['label'],
                tasks=m.load(f/'result.json')['n'],photos=0,signed=0,distance_m=None,home_mm=None,clearance_m=None,
                stable=None,blocked=None,reused_noise=None,redrawn=None,plant=None,strict=None)
            require(info['review_ms'] is not None and info['restart'] is None and not info['move_after'],'stress response')
            for r in steps+restarts:r['deg']=45
    meta=dict(batch=label,site=s,model=model,arm=arm,condition=case)
    drift,extras=controls(f,'common' if label=='共模' else arm,meta)
    info.update(batch=label,arm=arm,condition=case,path=path.relative_to(dest).as_posix(),**extras)
    for r in steps+restarts+checks:r.update(batch=label,arm=arm,condition=case)
    require(info['trace']==m.sha(path) and info['scenario']==case and info['site']==s and info['model']==model,'identity')
    return info,steps,restarts,checks,drift


def main(o,dest,label,out,count):
    root=dest/label
    maps,_,_,_,ref=t.inputs(o)
    require(maps==m.load(root/'地图.json'),'geometry')
    plan=m.load(root/'计划.json')
    data=m.load(root/'完成.json')
    rows=[[a[k] for k in ('site','model','arm','case')] for a in data]
    require(rows==plan['schedules'] and len(rows)==len(set(map(tuple,rows))) and plan['noise']==ref['noise'],'coverage')
    for key,r in zip(rows,data):
        s,d,arm,case=key
        require(m.load(root/arm/f'{s}_{d}_{case}.json')==r,'manifest')
    with ProcessPoolExecutor(count) as pool:
        results=list(pool.map(verify,[(o,dest,label,maps,plan['noise'],a) for a in data]))
    out.mkdir()
    for j,table in enumerate(('任务','回执','恢复','点检','停车')):
        entries=[r for z in results for r in ([z[0]] if j==0 else z[j])]
        require(len(entries) and all(set(r)==set(entries[0]) for r in entries),'schema '+table)
        csv_out(out/(table+'.csv'),entries)
        print(label,table,len(entries))

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),int(sys.argv[5]))
