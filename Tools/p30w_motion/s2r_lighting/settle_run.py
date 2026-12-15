"""Post-hoc MuJoCo experiment in which only archived trajectories enter the simulation."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import csv,json,sys
import numpy as np
from s2r_async import ground as g
from s2r_drift.watch import Bounded
from s2r_earlystop import coast
from . import settle_math as calc

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'unit_tests/task_p30w_s2r_lighting/settle'
OLD=ROOT/'unit_tests/task_p30w_s2r_scenecam/main'
PINS={'核验/后向.csv':'c4d30fc44d0b009a60976e545380a048dc0533f2d67c49fb9b501354b615df71',
      '核验/空场.csv':'f1369db88f558654a9bb484120f8e82f8e5469c1ad1a6eb92865ab6c17d1708a',
      '场景.json':'a485e6883558ef95fbb92c9c3fef8c1b2c0d9725f3519a3b11d06d59fd14d2b6',
      '后向/设计.json':'9a6072fe9e1ef61c2ce64be16152cdabf72b95b432fbd83da3953e4631d7273a',
      '后向/回执.json':'1a8f9a5a6825fb85fc795f51a55ec46de4b5b9cc9ce353faaa633da9eb481991'}


def require(ok,label):
    if not ok:raise ValueError(label)


def digest(*data):
    h=sha256()
    for d in data:h.update(np.ascontiguousarray(d).view(np.uint8))
    return h.hexdigest()


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def read(key):
    with (OLD/key).open(encoding='utf-8-sig') as f:
        items=list(csv.DictReader(f))
    result={r['site']:r for r in items}
    require(len(result)==len(items)==32 and set(result)=={'W'+str(n) for n in range(101,133)},'roster')
    return result


def inputs():
    for name,hash_ in PINS.items():require(sha(OLD/name)==hash_,'changed input '+name)
    maps=json.loads((OLD/'场景.json').read_text())['maps']
    rear=read('核验/后向.csv')
    require(set(maps)==set(rear),'layout')
    return maps,rear


def files(row):
    f=OLD/row['source']
    folder=f.parent.parent
    raw=next(v for v in f.parents if v.name=='lookout')/(row['site']+'-raw.npz')
    paths={'trace':f,'raw':raw,'log':f.with_name('review.json'),'peaks':folder/'hold.npz',
           'monitor':folder/'monitor.npz','async_sha':folder/'async.npz'}
    for key,p in paths.items():require(sha(p)==row[key],key+' digest')
    return paths


def state(w):
    d=w.data
    return np.r_[d.qpos[:7],d.qvel[:6],d.qpos[w.qi],d.qvel[w.vi]]


def fork(w,p,arm,mit,cmd):
    """Clone after exactly 200 ms of quiet bins. Keep the simulated MIT tape, PD and delay."""
    u=copy(w);u.data=copy(w.data);u.model=copy(w.model);u.previous=w.previous.copy()
    u.aged=tuple(v.copy() for v in w.aged);u.actor=copy(w.actor)
    probe=copy(p)
    for k in ('load','mu','x','positions','elapsed','effort'):setattr(probe,k,[])
    probe.seen=set()
    leg=w.previous[:12,0].copy()
    u.actor.step=lambda *args:calc.targets(arm,mit[j],leg)
    ground=g.mu if arm not in ('dry','slippery') else (lambda x:1. if arm=='dry' else .24)
    if arm=='normal_only':
        gravity=u.model.opt.gravity
        gravity[:]=probe.n*np.dot(probe.n,gravity)
    samples=[state(w)[:13]]
    real_step=g.mj.mj_step
    def sample(model,data):
        real_step(model,data)
        samples.append(np.concatenate([data.qpos[:7],data.qvel[:6]]))
    with patch.object(g.hold_plant,'mu',ground),patch.object(g.mj,'mj_step',sample):
        for j,v in enumerate(cmd):
            current,hit=probe.step(u,v)
            require(not hit and not hasattr(probe,'issue'),'fork contact')
            np.testing.assert_array_equal(current[12:],mit[j,12:])
    require(len(samples)==1+40*len(cmd),'fork horizon')
    return np.asarray(samples)


def one(job):
    tmp,scene,row=job
    site=row['site']
    paths=files(row)
    with np.load(paths['trace']) as z:
        b=int(row['restart_ms'])//20
        warm=z['warm'];cmd=z['command'][:b];mit=z['mit'][:b];ref=z['plant'][:b]
        load=z['forces'][:160+b]
    with np.load(paths['peaks']) as z:
        xy=z['peak_xy'][160:160+b];spin=z['peak_spin'][160:160+b];mu=z['mu'][:160+b]
    with np.load(paths['raw']) as z:leg=z['leg'][160:160+b]
    i=int(row['seen_ms'])//20
    k=i+int(row['cmd_zero_ms'])//20
    a,_,_=calc.window(xy,spin,i,b)
    c=a+10
    require(i<k<a<c<b and (a-i)*20==int(row['quiet_ms']) and not cmd[k:].any() and
            np.max(np.abs(cmd[k-1]))>1.e-10,'stationary request')
    out={}
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(g.sim.gc.EXTRA,g.SURF),             patch.object(g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu):
        w,p=g.sim.setup(scene,'DW','sr9')
        require(g.physical(w,p,'DW','sr9')['angle']==-2.25,'plane')
        log=[]
        coast.attach(w,'split',log)
        call=w.actor.step
        watch=Bounded('ramp')
        def act(omega,down,q,v,command):
            raw=call(omega,down,q,v,command)
            if j<0:return raw if j< -80 else watch.apply(command,q[-4:],v[-4:],raw)
            if j>=k-1:return raw
            return mit[j].copy()
        w.actor.step=act
        real_step=g.mj.mj_step
        samples=[]
        def sample(model,data):
            real_step(model,data)
            if j>=a:samples.append(np.concatenate([data.qpos[:7],data.qvel[:6]]))
        for j in range(-160,b):
            if j==c:
                for arm in calc.ARMS:
                    out[arm]=fork(w,p,arm,mit[c:b],cmd[c:b])
            if j==a:samples.append(state(w)[:13])
            with patch.object(g.mj,'mj_step',sample):
                y,hit=p.step(w,cmd[j] if j>=0 else np.zeros(3))
            require(not hit and not hasattr(p,'issue'),'baseline contact')
            truth=warm[j] if j<0 else ref[j]
            require(np.array_equal(state(w)[:len(truth)],truth),f'{site} state {j}')
            if j>=k-1:require(np.array_equal(y,mit[j]),f'{site} MIT {j}')
        require(np.array_equal(np.asarray(p.mu),mu) and np.array_equal(np.asarray(p.load),load),'loads')
        np.testing.assert_array_equal(np.asarray([r[0] for r in log[160+k:]]),leg[k:])
        out['native']=np.asarray(samples)
        np.testing.assert_array_equal(out['native'][400:],out['replay'])
        block=out['native'][1:].reshape(-1,40,13)
        np.testing.assert_array_equal(np.hypot(block[:,:,7],block[:,:,8]).max(1),xy[a:b])
        np.testing.assert_array_equal(np.linalg.norm(block[:,:,10:13],axis=2).max(1),spin[a:b])
        np.testing.assert_array_equal(block[:,39,:],ref[a:b,:13])
    with (tmp/(site+'.npz')).open('xb') as f:np.savez(f,**out)
    print('MATCH',site,'closed',b-k,'bins',*(round(calc.sampled(out[arm])['peak_mm_s'],4)
          for arm in calc.ARMS),flush=True)


def run(tmp,only=()):
    maps,rear=inputs()
    keys=only or tuple(sorted(rear))
    tmp.mkdir()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(one,[(tmp,maps[k],rear[k]) for k in keys]))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
