"""Isolate the feedback used by the policy from physics. Sensors never change the integrator state."""
from .sample import *
from .source import *
from s2r_rebound.real_source import cases,plant,asof,M
from s2r_rebound.real_run import digest
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,time,tempfile,json,multiprocessing
from unittest.mock import patch
from functools import partial
ARMS=tuple(f'm{mask:02d}' for mask in range(16))+('teacher','state_age','imu_age','both_age')
def signature():
    from . import sample
    files=[Path(__file__),Path(sample.__file__),Path(plant.__file__),Path(plant.sim.__file__),OLD/'验收.md',OLD.parent/'real/正式/事件.csv',HERE/'plan.md']
    return dict(parent=PIN,arms=ARMS,hashes={p.name:sha(p) for p in files})
def inputs():
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    return {record[0]:record for record in cases()}
def compare(case,arm):
    require(arm in ARMS,'unknown arm')
    key,r,a,order,rows,_=case
    mask=int(arm[1:]) if arm.startswith('m') else 15 if arm=='teacher' else 0
    j,g=calibrate(r,a['t'][0]+1500000)
    j=j if arm in ('both_age','state_age') else 4
    g=g if arm in ('both_age','imu_age') else 10
    sim=plant.sim
    native=sim.prior.install
    fired=[];audit=[]
    def install(runner,seed,mode):
        original=native(runner,seed,mode)
        offset=original[2]
        runner.events=sim.phase.transfer.timed.sequence(j,g,sorted(set(map(int,runner.delay[:,0]))))
        ticks=runner.ticks
        f=runner.actor.feed
        send=f.action
        # After moving, intervene only at policy observations, never at qpos/qvel.
        if mask:
            data=observe(r,order,ticks)
        active=False
        def inject(walk,omega,gravity,q,v,cmd,old=None):
            nonlocal active
            i=len(runner.targets)
            if walk:active=True
            fired.append(i)
            if not mask or not active:return send(walk,omega,gravity,q,v,cmd,old)
            w,down,x,dx,mit,st,it,mt=[k[i] for k in data]
            require(old is None and max(st,it,mt)<ticks[i],'future')
            audit.append([ticks[i],st,it,mt])
            if mask&8:omega,gravity=w,down
            q=mix(q,x,mask)
            # prior.install adds the seed encoder offset once before the actor.
            if mask&4:q[12:]-=offset
            return send(walk,omega,gravity,q,mix(v,dx,mask),cmd,mit if arm=='teacher' else None)
        f.action=inject
        return original
    with patch.object(sim.prior,'install',install),patch.object(plant,'TemporaryDirectory',partial(tempfile.TemporaryDirectory,dir=HERE)):
        z,_,seed=plant.predict(key,r,a,set())
    require(seed<a['t'][0] and not z['events'].reshape(-1,6)[:,4].any(),'leak')
    return z,dict(joint=j,imu=g,seed=seed,fired=np.asarray(fired),audit=np.asarray(audit,dtype=np.int64).reshape(-1,4))
def entry(key,arm):
    case=raw[key]
    z,details=compare(case,arm)
    ref=events[case[4][0][0]]
    h=digest(z['history'],z['mit'])
    if arm=='m00' or (arm.endswith('age') and key=='D1'):require(ref['forecast']==h,'diverged baseline '+key)
    f=dest/key/(arm+'.npz')
    with f.open('xb') as fd:
        np.savez_compressed(fd,**details,**{p:z[p] for p in ('tick','history','mit','walk','shaped','sensor')})
    return dict(record=key,arm=arm,signature=h,file=sha(f),joint=details['joint'],imu=details['imu'],
             ticks=len(z['tick']),fires=len(details['fired']),swapped=len(details['audit']))
def run(out,n,subset=None):
    global events,dest,raw
    dest=out
    raw=inputs()
    events={r['clip']:r for r in read(OLD.parent/'real/正式/事件.csv')}
    put(out/'方案.json',signature())
    for k in raw:(dest/k).mkdir()
    start=time.monotonic();result=[];errors=[]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        todo={pool.submit(entry,k,arm):(k,arm) for k,arm in (subset or [(k,arm) for arm in ARMS for k in raw])}
        for i,f in enumerate(as_completed(todo),1):
            try:
                info=f.result()
                result.append(info)
                print(i,round(time.monotonic()-start,1),todo[f],info['swapped'],flush=True)
            except Exception as e:
                if not errors:__import__('traceback').print_exc()
                errors.append((*todo[f],str(e)))
    if errors:put(dest/'未达.json',errors)
    dump(out/'摘要.csv',sorted(result,key=lambda r:(r['record'],r['arm'])))
    require(not errors,str(errors[:2]))
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir()
    run(out,int(sys.argv[2]),None if len(sys.argv)==3 else [('右横移_001',a) for a in ('m00','m15','teacher','both_age')])
