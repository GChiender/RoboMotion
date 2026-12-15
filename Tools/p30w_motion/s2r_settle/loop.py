"""Free-running sensor-age ablations under the same factory policy and accepted SE2 commands."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from s2r_clock import assess as a,engine as e,timing
from s2r_clock.assess import sha,read,load,write,require,csv_out,p
from .pair import FAMILIES,TRAIN,TEST,GRID

MODES=('stock','joint','imu','both','reverse')

def ages(v,mode):
    require(mode in MODES and set(v)==set(FAMILIES) and all(type(x)is int and x in GRID for x in v.values()),'age')
    require(v['yaw']==0,'down is one orientation, yaw lag requires a separate model')
    j=0 if mode in ('stock','imu') else -1 if mode=='reverse' else 1
    g=0 if mode in ('stock','joint') else -1 if mode=='reverse' else 1
    d=[j*v[k] for k in FAMILIES[:4]]
    rp=g*v['rp']
    return dict(q=tuple(4+max(0,-x) for x in d),v=tuple(4+max(0,x) for x in d),
                gyro=(10+max(rp,0),)*2+(10,),down=10+max(-rp,0))

def schedule(stamp,start,end,age):
    events={}
    def at(i,tag,value=0):
        if 0<=i<=end:events.setdefault(i,[]).append((tag,value))
    for now in range(0,end+1,40):at(now,'score')
    for k,time in enumerate(stamp-start):
        slot=e.slot(time)
        for tag in ['q','v','gyro']:
            for delay in sorted(set(age[tag])):
                mask=np.flatnonzero(np.array(age[tag])==delay)
                if tag!='gyro':mask=np.concatenate([np.arange(4*i,4*i+4) for i in mask])
                at(slot-delay,tag,mask)
        at(slot-age['down'],'down')
        at(slot,'publish',k)
        at(slot+8,'hip')
    return events

def simulate(request,board,guard,clock,age,seed=None,physical=None,*,factory=e.create,extra=None):
    require(np.all(np.diff(board)==timing.FRAME),'clock')
    delta,first=clock
    r,idx=factory(request,board,guard,delta,physical)
    r.fire[:]=timing.cycle(r.walking,first)
    w,d=r.world,r.data
    require(w.model.opt.timestep==.0005 and set(r.delay.ravel()) in ({0,8},{0,8,11}),'model')
    require([name.split('_')[1] for name in r.actor.driver.walk.names]==[x for x in ['hip','thigh','calf','foot'] for i in range(4)],'order')
    if seed is not None:seed(r)
    stamp=r.ticks[:-2]
    end=40*(len(board)-1)
    events=schedule(stamp,int(board[0]),end,age)
    if extra:
        times=[e.slot(t) for t in stamp-int(board[0])]
        for at in extra(times,sorted(set(r.delay.ravel())),end):events.setdefault(at,[])
    else:require(11 not in r.delay,'missing wheel delay')
    start=d.time
    prev=latest=0
    rows=[];obs=[]
    for now in sorted(events):
        if now!=prev:
            target=e.held(r.delay,w.previous,r.prior_target,prev-latest)
            r._advance(target,now-prev)
            prev=now
        for tag,k in events[now]:
            if tag=='score':
                require(not any(v.number for v in d.warning),'physics')
                rows.append(e.record(r))
            elif tag=='q':r.pos[k]=d.qpos[w.qi[k]]
            elif tag=='v':r.vel[k]=d.qvel[w.vi[k]]
            elif tag=='gyro':r.omega[k]=d.qvel[3+k]
            elif tag=='down':r.down=w.gravity()
            elif tag=='publish':
                require(len(r.targets)==k,'sequence')
                obs.append(np.r_[r.omega,r.down,r.pos,r.vel])
                r.prior_target=w.previous
                if r.fire[k]:
                    w.previous=r.actor.step(r.omega,r.down,r.pos,r.vel,[0.,0.,r.filtered[k]])
                r.targets.append(w.previous)
                latest=now
    require(abs(d.time-start-end*.0005)<1e-8 and len(rows)==len(board),'time drift')
    require(len(r.targets)==len(stamp) and np.isfinite(rows).all(),'count')
    return dict(board=board,sim=np.asarray(rows),mit=np.asarray(r.targets),ticks=stamp,
                fire=r.fire[:-2],walking=r.walking[:-2],observation=np.asarray(obs),profile=r.shaped[:-2],
                target_index=e.requests_for(idx,0,len(stamp)))

def summarize(raw,b,z,key):
    q=a.quality(raw,b,0,z)
    results=[];axes=[]
    for window,(lo,hi) in a.windows(b,0,0).items():
        scores,axis=a.score(q,lo,hi)
        fields=dict(**key,window=window)
        results.append(dict(**fields,**scores))
        for joint,error,limit in zip(raw['joint_names'],axis,p.LIMIT,strict=True):
            axes.append(dict(**fields,joint=joint,rmse=error,limit=limit,ok=int(error<=limit)))
    return results,axes

def save(dest,raw,b,z,key):
    rows,axes=summarize(raw,b,z,key)
    f=dest/(key['source']+'_'+key['mode']+'.npz')
    with f.open('xb') as h:np.savez_compressed(h,**z,axis_names=b['axis_names'],order=b['order'])
    return rows,axes,dict(**key,file=f.name,sha256=sha(f))

def one(job):
    inputs,prior,dest,n,mode,actual=job
    raw,b,_,_,clock=a.setup(inputs,n,0,0)
    z=simulate(p.policy_closed.bare(raw),b['board'],b['lag'],clock,actual)
    prev=prior/('开发' if n in TRAIN else '复验')/(n+'_0_both.npz')
    with np.load(prev) as old:
        for k in (['sim','mit'] if mode=='stock' else [])+['fire','walking','target_index','profile','ticks','board']:
            np.testing.assert_array_equal(z[k],old[k])
    return save(dest,raw,b,z,dict(source=n,mode=mode))

def export(res,dest):
    summaries=[row for tab,_,_ in res for row in tab]
    csv_out(dest/'误差.csv',summaries)
    csv_out(dest/'逐轴.csv',[row for _,tab,_ in res for row in tab])
    csv_out(dest/'轨迹.csv',[r for _,_,r in res])
    for r in summaries:
        if r['window']=='whole':
            print(r['source'],r['mode'],*[round(r[k],4) for k in ('leg','wheel','yaw','tilt','gyro','axes')])

def run(inputs,prior,folder):
    values=load(folder/'frozen.json')['lag_ticks']
    dest=folder/'自由积分'
    dest.mkdir()
    config={m:ages(values,m) for m in MODES}
    write(dest/'design.json',dict(ages=config,unit_ms=.5,code=sha(Path(__file__)),prior=sha(prior/'SHA256SUMS'),
                                  choice=sha(folder/'frozen.json')))
    jobs=[(inputs,prior,dest,n,k,v) for n in TRAIN+TEST for k,v in config.items()]
    with ProcessPoolExecutor(max_workers=7) as pool:export(list(pool.map(one,jobs)),dest)

if __name__=='__main__':
    *inputs,prior,folder=map(Path,sys.argv[1:])
    run(tuple(inputs),prior,folder)
