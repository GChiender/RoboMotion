"""Independent local outcome audit. No training, controller mutation or physics stepping."""
from pathlib import Path
import sys
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import branch as b
from .branch import m, read, csv_out, require, sim, c


def labels(x,goal,h,arm):
    require(x.shape==(155,20) and np.isfinite(x).all(),'full local branch')
    tail = x[-25:]
    w,a,y,z = tail[:,3:7].T
    angle = np.arctan2(2*(z*w+a*y),w*w+a*a-y*y-z*z)
    yaw = float(np.degrees(abs(np.arctan2(np.sin(h-angle),np.cos(h-angle)))).max())
    distance = float(np.max(np.linalg.norm(tail[:,:2]-goal,axis=1))*1000.)
    speed = float(np.linalg.norm(tail[:,7:9],axis=1).max())
    spin = float(np.linalg.norm(tail[:,10:13],axis=1).max())
    active = np.flatnonzero(x[:,16:19].any(axis=1))
    zeros = len(x)-int(active[-1])-1 if len(active) else len(x)
    torque = float(x[:,19].max())
    invalid = int(zeros<25 or speed>.01 or spin>.05 or torque>60.)
    outside = int(yaw>5. or distance>80.)
    loss = min(36.,yaw*yaw+(distance/40.)**2) + .15*(c.ACTIONS[arm]/.14)**2 + 15*invalid + 12*outside
    return dict(yaw=yaw,dist_mm=distance,speed=speed,spin=spin,wheel_nm=torque,zero_ticks=zeros,
                invalid=invalid,outside=outside,cost=loss,ticks=len(x))


def points(observation,requested,tasks):
    # Check the trigger on pre-centering approach commands, independently of find_points.
    state = c.Terminal(None)
    events = {}
    adjustments = 0
    for k,row in enumerate(observation):
        index = int(row[1])
        _,goal,h,inspect = tasks[index]
        permit = bool(row[17] and not inspect and requested[k].any())
        x,y,theta = row[2:5]
        pose = sim.instant(x,y,round(float(theta),5))
        raw = m.yaw.BASE(pose,goal,h,permit)
        adjustments += int(raw[0]<=0 and requested[k,0]>0)
        state.tick(x,y,theta,goal,h,raw,permit)
        if state.decision:
            events[k,index] = state.decision[0]
    logged = {(k,i):x for k,i,x in b.find_points(observation,requested,tasks)}
    require(logged.keys()==events.keys(),'pre/post-centering triggers')
    for key in events:
        np.testing.assert_array_equal(logged[key],events[key])
    return events,adjustments


def independent_features(history, goal, h):
    """Use only the inclusive 11-packet prefix, from positions and headings."""
    require(history.shape[0]==11 and np.all(np.diff(history[:,0])==20),'history')
    dx,dy = np.asarray(goal)[:,None]-history[:,2:4].T
    forward = dx*np.cos(h)+dy*np.sin(h)
    side = dy*np.cos(h)-dx*np.sin(h)
    angles = np.degrees((h-history[:,4]+np.pi)%(2*np.pi)-np.pi)
    require(forward[-2]>.12 and .04<forward[-1]<=.12,'threshold crossing')
    return np.array([forward[-1]*1000,side[-1]*1000,angles[-1],
                     angles[0]-angles[-1],angles[6]-angles[-1],
                     (side[0]-side[-1])*1000,(side[6]-side[-1])*1000,
                     (forward[0]-forward[-1])*1000,np.sin(h),np.cos(h)])


def single(job):
    site,dir_,p,raw,receipt,records = job
    result = m.load(p/'result.json')
    origin = p/result['name']
    trace = origin/'trace.npz'
    verify = origin/'review.json'
    require(m.sha(trace)==result['npz']==raw['trace']==receipt['source'],'archive source')
    require(m.sha(verify)==result['decision'],'goals')
    tasks = m.load(verify)['tasks']
    require(m.sha(dir_/(site+'.npz'))==receipt['receipt'],'branch digest')
    with np.load(trace,allow_pickle=False) as z:
        ob,req,plant,cmd = [z[k]for k in ('observations','requested','plant','command')]
    require(len(ob)==int(receipt['frames']),'length')
    np.testing.assert_array_equal(ob[:,0],np.arange(len(ob))*20)
    events,adjustments = points(ob,req,tasks)
    require(len(events)==int(receipt['triggers'])==int(receipt['kept']) and int(receipt['omitted'])==0,'selection')
    stage = 'train' if site in b.SITES[:16] else 'audit'
    items = {(int(v['k']),int(v['step']),int(v['arm'])):v for v in records}
    require(len(items)==len(records)==len(events)*5,'unique observations')
    rows = []
    with np.load(dir_/(site+'.npz'),allow_pickle=False)as saved:
        require(len(saved.files)==len(items),'archive contents')
        for (k,i),feature in sorted(events.items()):
            _,goal,h,inspect = tasks[i]
            require(k>=10 and k+100<=len(ob) and not inspect and cmd[k-1].any(),'moving')
            require(np.all(ob[k-10:k+100,1]==i) and ob[k-10:k+100,17].all(),'task/permit')
            require((req[k-10:k+1,0]>0).all() and (req[k:k+100,0]>=0).all(),'direction')
            np.testing.assert_allclose(feature,independent_features(ob[k-10:k+1],goal,h),atol=1e-9,rtol=0)
            initial = None
            for arm in range(5):
                original = items[k,i,arm]
                require(original['stage']==stage and float(original['extra'])==c.ACTIONS[arm],'partition/action')
                np.testing.assert_array_equal(feature,[float(original[n])for n in c.LABELS])
                x = saved[f'b{k}_{arm}']
                if not arm:
                    initial = x[0,13:16].copy()
                    np.testing.assert_array_equal(x[:100,:13],plant[k:k+100,:13])
                    np.testing.assert_array_equal(x[:100,16:19],cmd[k:k+100])
                # A new yaw contribution is the only modification at the common branching state.
                expected = c.adjust(initial,feature[0]/1000.,arm,True)
                np.testing.assert_allclose(x[0,13:16],expected,rtol=0,atol=1e-12)
                previous = np.vstack([cmd[k-1],x[:-1,16:19]])
                expected = previous+np.clip(x[:,13:16]-previous,[-.02,-.02,-.04],[.02,.02,.04])
                np.testing.assert_array_equal(x[:,16:19],expected)
                require((x[:,2]>=.25).all() and
                        (2*(x[:,4]**2+x[:,5]**2)<=1.-math.cos(math.pi/4)).all(),'attitude')
                outcome = labels(x,goal,h,arm)
                difference = max(abs(value-float(original[name]))for name,value in outcome.items())
                require(difference<1e-9,'physical target/score')
                rows.append(dict(site=site,step=i,stage=stage,k=k,arm=arm,history_start_ms=(k-10)*20,
                                 trigger_ms=20*k,**outcome,max_abs_diff=difference))
    return rows,dict(site=site,stage=stage,frames=len(ob),first_crossings=len(events),arms=len(rows),
                     filtered=int(receipt['omitted']),center_forward_ticks=adjustments,
                     trace=m.sha(trace),review=m.sha(verify),branch=receipt['receipt'])


def run(old,source,out):
    require(m.sha(old/'SHA256SUMS')==b.trials.PRIOR,'source manifest')
    manifest = {x[68:]:x[:64] for x in (old/'SHA256SUMS').read_text().splitlines()}
    data = source/'物理分支'
    policy = m.load(source/'训练/冻结.json')
    require(m.sha(data/'分支.csv')==policy['branches'] and m.sha(data/'冻结.json')==policy['frozen'],'training link')
    require(m.load(data/'冻结.json')['code']==b.files(),'frozen code')
    listing = old/'视场复核/任务.csv'
    require(m.sha(listing)==manifest['视场复核/任务.csv'],'task list')
    by_site = {v['site']:v for v in read(listing)}
    receipt = {v['site']:v for v in read(data/'来源.csv')}
    samples = read(data/'分支.csv')
    jobs = []
    for site in b.SITES:
        path = old/'视场/45/normal'/by_site[site]['source']
        require(m.sha(path/'result.json')==manifest[(path/'result.json').relative_to(old).as_posix()],'source link')
        jobs.append((site,data,path,by_site[site],receipt[site],[v for v in samples if v['site']==site]))
    with ProcessPoolExecutor(max_workers=7)as pool:
        results = list(pool.map(single,jobs))
    rows = [v for group,_ in results for v in group]
    require(len(rows)==len(samples)==2325 and sum(v['stage']=='train'for v in rows)==336*5,'totals')
    out.mkdir()
    csv_out(out/'分支核对.csv',rows)
    csv_out(out/'来源与时序.csv',[v for _,v in results])
    print(len(rows),max(v['max_abs_diff']for v in rows),sum(v['outside']for v in rows),
          sum(v['invalid']for v in rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
