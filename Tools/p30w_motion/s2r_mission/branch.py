"""One simulation state per approach and five actions. The original policy is never retrained."""
import copy,math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from . import controller as c
from s2r_provenance import trials
from s2r_provenance.trials import m,read,csv_out

g=m.g
sim=m.sim
PLAN=g.ROOT/'unit_tests/task_p30w_s2r_mission/main/plan.md'
SOURCE='98732e1b77fc882fe7920e4be57560fc2144530a42bae2c611bc8a835d96990e'
SITES=tuple('P%02d'%j for j in range(1,23))
LIMIT=155
require=m.require

def files():
    paths=[Path(__file__),Path(c.__file__),PLAN,Path(g.hold_plant.__file__),Path(g.d.ramp.__file__),Path(m.watch.__file__)]
    return {str(p.relative_to(g.ROOT)):m.sha(p) for p in paths}

def hook(w):
    actor=w.actor.step
    agent=m.watch.Bounded('ramp')
    def step(omega,down,q,v,cmd):
        raw=actor(omega,down,q,v,cmd)
        return raw if w.steps<80 else agent.apply(cmd,q[-4:],v[-4:],raw)
    w.actor.step=step

def duplicate(w,plant):
    u=copy.copy(w)
    u.data=copy.copy(w.data)
    u.model=copy.copy(w.model)
    u.previous=w.previous.copy()
    u.aged=tuple(v.copy() for v in w.aged)
    u.actor=copy.copy(w.actor)
    u.actor.world=u
    del u.actor.step
    driver=w.actor.driver
    keep={id(a._session):a._session for a in [driver.stand,driver.walk]}
    u.actor.driver=copy.deepcopy(driver,keep)
    probe=copy.copy(plant)
    for key in ('load','mu','x','positions','elapsed'):setattr(probe,key,[])
    probe.seen=set()
    probe.controller(u,12,False)
    hook(u)
    return u,probe

def classify(poses,effort,goal,h,zeros,issue):
    a=np.asarray(poses)
    tail=a[-25:]
    dif=np.array([sim.gc.wrap(h-sim.gc.heading(q)) for q in tail])
    distance=np.linalg.norm(tail[:,:2]-goal,axis=1)*1000
    yaw=float(np.max(abs(np.degrees(dif))))
    speed=float(np.linalg.norm(tail[:,7:9],axis=1).max())
    spin=float(np.linalg.norm(tail[:,10:13],axis=1).max())
    peak=float(np.max(np.asarray(effort)[:,0]))
    invalid=bool(issue or len(a)!=LIMIT or zeros<25 or speed>.01 or spin>.05 or peak>60.)
    return dict(yaw=yaw,dist_mm=float(distance.max()),speed=speed,spin=spin,wheel_nm=peak,
        invalid=int(invalid),outside=int(yaw>5 or distance.max()>80),ticks=len(a),zero_ticks=zeros)

def cost(r,delta):
    # Squared degrees, penalize .08 m as strongly as 2 degrees. Keep rare failures bounded.
    return min(36.,r['yaw']**2+(r['dist_mm']/40)**2)+.15*(delta/.14)**2+15*r['invalid']+12*r['outside']

def roll(w,p,goal,h,initial,k,arm,original):
    u,probe=duplicate(w,p)
    command=initial.copy()
    stopped=False;history=[];zeros=0
    for j in range(LIMIT):
        x,y,theta,_=sim.packet(u)
        est=sim.instant(x,y,theta)
        base=m.yaw.BASE(est,goal,h,not stopped)
        a,_=m.yaw.geometry(est,goal,h)
        desired=c.adjust(base,a,arm,not stopped)
        stopped=stopped or not any(desired)
        command+=np.clip(np.asarray(desired)-command,[-.02,-.02,-.04],[.02,.02,.04])
        zeros=zeros+1 if not command.any() else 0
        mit,hit=probe.step(u,command)
        q=u.data.qpos
        body=np.r_[q[:7],u.data.qvel[:6]]
        history.append(np.r_[body,desired,command,probe.effort[-1][0]])
        if not arm and j<100:
            require(np.array_equal(original['command'][k+j],command),'branch command '+str((k,j)))
            require(np.array_equal(original['plant'][k+j,:13],body) and np.array_equal(original['mit'][k+j],mit),
                    'simulation state mismatch '+str((k,j)))
        issue=bool(hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1.-math.cos(math.pi/4) or hasattr(probe,'issue'))
        if issue:break
    series=np.array(history)
    r=classify(series,probe.effort,goal,h,zeros,issue)
    return dict(arm=arm,extra=c.ACTIONS[arm],cost=cost(r,c.ACTIONS[arm]),**r),series

def find_points(ob,requested,tasks):
    driver=c.Terminal(None)
    for k,row in enumerate(ob):
        i=int(row[1])
        _,xy,h,inspect=tasks[i]
        # Prior yaw is reconstructed from the delivered quaternion, exactly as the plant saw it.
        x,y,theta=row[2:5]
        permit=bool(row[17] and not inspect and requested[k,0]>0)
        driver.tick(x,y,theta,xy,h,requested[k],permit)
        if driver.decision is not None:
            yield k,i,driver.decision[0]

def extract(job):
    base,out,scene,source,limit=job
    site=source['site']
    path=base/'视场/45/normal'/source['source']
    f=path/m.load(path/'result.json')['name']
    require(m.sha(f/'trace.npz')==source['trace'],'source')
    with np.load(f/'trace.npz',allow_pickle=False) as z:
        old={name:z[name] for name in ('observations','mit','command','requested','plant','warm')}
    ob=old['observations']
    tasks=m.load(f/'review.json')['tasks']
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu):
        w,p=sim.setup(scene,'DW','sr9')
        hook(w)
        samples=dict()
        points={k:(i,state) for k,i,state in find_points(ob,old['requested'],tasks)}
        rows=[];skips=[]
        for k in range(-160,len(ob)):
            if k in points:
                i,state=points[k];_,xy,h,_=tasks[i]
                # Exclude local outcomes censored by the next graph decision or interruption.
                # No such test is used by the policy at inference.
                last=ob[k:k+100]
                why=None
                if len(last)<100:why='end'
                elif not (last[:,1]==i).all():why='next'
                elif not last[:,17].all():why='interruption'
                elif (old['requested'][k:k+100,0]<0).any():why='reverse'
                if why:skips.append(dict(site=site,step=i,k=k,reason=why))
                else:
                    ref=old['command'][k-1]
                    for a in range(len(c.ACTIONS)):
                        r,history=roll(w,p,xy,h,ref,k,a,old)
                        samples['b%d_%d'%(k,a)]=history
                        rows.append(dict(site=site,step=i,k=k,stage='train' if site in SITES[:16] else 'audit',
                            **dict(zip(c.LABELS,state)),**r))
                    if limit and len(rows)//5>=limit:break
            mit,hit=p.step(w,np.zeros(3) if k<0 else old['command'][k])
            pose=np.r_[w.data.qpos[:7],w.data.qvel[:6]]
            expected=old['warm'][k+160] if k<0 else old['plant'][k,:13]
            require(not hit and np.array_equal(expected,pose) and (k<0 or np.array_equal(mit,old['mit'][k])),
                'prefix mismatch '+str((site,k,w.steps)))
    file=out/(site+'.npz')
    with file.open('xb') as fp:np.savez_compressed(fp,**samples)
    report=dict(site=site,source=source['trace'],receipt=m.sha(file),frames=len(ob),triggers=len(points),
        kept=len(rows)//5,omitted=len(skips))
    print(report['site'],report['frames'],report['kept'],report['omitted'],flush=True)
    return rows,skips,report

def main(o,out,n,limit=0):
    v=o/'视觉';prev=v/'停车定位01'
    g.d.offline()
    require(m.sha(prev/'SHA256SUMS')==trials.PRIOR and m.sha(v/'定位更新01/SHA256SUMS')==SOURCE,'baseline')
    sites=m.load(v/'动静切换01/全部地图.json')
    rec={a['site']:a for a in read(prev/'视场复核/任务.csv')}
    batch=SITES[:1] if limit else SITES
    out.mkdir()
    m.write(out/'冻结.json',dict(sites=batch,inputs=trials.PRIOR,prior=SOURCE,limits=LIMIT,code=files(),actions=c.ACTIONS,
        labels=c.LABELS,reg=c.REG,threshold=c.THRESHOLD,train=SITES[:16],audit=SITES[16:],
        columns=['x','y','z','qw','qx','qy','qz','vx','vy','vz','wx','wy','wz','reqX','reqY','reqZ','cmdX','cmdY','cmdZ','maxNm']))
    with ProcessPoolExecutor(n) as pool:
        groups=list(pool.map(extract,[(prev,out,sites[s],rec[s],limit) for s in batch]))
    for j,name in enumerate(['分支','未用']):
        rows=[row for r in groups for row in r[j]]
        if rows:csv_out(out/(name+'.csv'),rows)
    csv_out(out/'来源.csv',[g_[2] for g_ in groups])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),*map(int,sys.argv[3:]))
