"""Reintegrate the first rear-stop prefix from SR9, then close the simulated policy loop."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_lighting import settle_run as prev,settle_math as calc
from s2r_lighting.settle_run import require,digest,g,coast,state,Bounded
from s2r_mission import branch
from s2r_frontier.surface import sample
from s2r_recovery import stop_hold
from . import brake

PILOT=('W104','W106','W107','W109','W118','W125')
FIRST=('base','rate2','rate3','rate4','rate5','ema25','ema50')


STAGES={
  'first':FIRST,
  'second':('base','lead05','lead1','lead2','lead3'),
  'third':tuple(f'lead{gain}_{k}' for k in (12,24,32) for gain in (2,4))+('anchor25','anchor50','anchor75'),
  'fourth':tuple(f'{joint}{gain}' for joint in ('thigh','calf') for gain in (-1,2,4)),
  'fifth':tuple(f'trend{gain}_{k}_{end}' for gain in (4,6) for k in (24,32,40) for end in (60,100)),
  'sixth':tuple(f'part_{part}' for part in brake.PARTS),
  'seventh':tuple(f'prox{gain}_{calf}' for gain in (4,6,8) for calf in (0,1,2)),
  'eighth':tuple(f'shape{gain}_{calf}_{k}' for gain in (6,8) for calf in (0,1,2) for k in (24,32)),
}
FORMAL=('base','prox6_1','prox6_0','prox6_2','shape8_1_24')


def compare(x,a,first):
    full=x[(a-first)*40:]
    allvals=calc.sampled(full)
    done=calc.sampled(full[400:])
    return dict(net=allvals['net_mm'],confirmed=done['net_mm'],excursion=allvals['excursion_mm'],
       confirmed_excursion=done['excursion_mm'],peak=allvals['peak_mm_s'],spin=allvals['peak_spin_rad_s'],
       confirmed_peak=done['peak_mm_s'],xy_bins=int(done['xy_active_bins']),spin_bins=int(done['spin_active_bins']),
       confirm_path=done['distance_mm'],passed=int(not (allvals['xy_active_bins'] or allvals['spin_active_bins'])))


def rollout(w,p,obs,scene,goal,heading,cmd,ref,mit,ix,arm):
    k0,b,seen,original=ix
    strategy=brake.Filter(arm)
    logs=[];edits=[];native=[];records=[];orders=[];sensors=[]
    stateful=stop_hold.controller()('ramp')
    stateful.xy.extend(map(tuple,obs[k0-5:k0,2:4]))
    def install(u):
        coast.attach(u,'split',logs)
        actor=u.actor.step
        def step(omega,down,q,v,command):
            incoming=actor(omega,down,q,v,command)
            filtered=strategy.step(True,command,incoming)
            stateful.observe(*delivered,goal,heading)
            actual=stateful.apply(command,q[-4:],v[-4:],filtered)
            edits.append(np.max(abs(filtered[:12,0]-incoming[:12,0])))
            sensors.append(np.r_[delivered,omega,q,v])
            native.append(incoming)
            return actual
        u.actor.step=step
    with patch.object(branch,'hook',install):u,plant=branch.duplicate(w,p)
    samples=[state(u)[:13]]
    real_step=g.mj.mj_step
    def meter(model,data):
        real_step(model,data)
        samples.append(np.concatenate([data.qpos[:7],data.qvel[:6]]))
    with patch.object(g.mj,'mj_step',meter):
        for j in range(k0,b):
            delivered=sample(u)
            y,hit=plant.step(u,cmd[j])
            require(not hit and not hasattr(plant,'issue'),'contact')
            records.append(state(u))
            orders.append(y)
    x=np.asarray(samples);h=np.asarray(records);orders=np.asarray(orders);native=np.asarray(native)
    edits=np.asarray(edits)
    delta=np.flatnonzero(edits>0)
    begin=delta[0] if len(delta) else len(edits)
    np.testing.assert_array_equal(h[:begin],ref[k0:k0+begin])
    np.testing.assert_array_equal(orders[:begin],mit[k0:k0+begin])
    np.testing.assert_array_equal(x[40::40],h[:,:13])
    np.testing.assert_array_equal(native[:,:12,1:],orders[:,:12,1:])
    if arm in FORMAL:
        rebuilt=brake.reconstruct(np.ones(len(orders),dtype=bool),cmd[k0:b],native[:,:12,0],arm)
        np.testing.assert_array_equal(rebuilt,orders[:,:12,0])
    block=x[1:].reshape(-1,40,13)
    speed=np.hypot(block[:,:,7],block[:,:,8]).max(1)
    spin=np.linalg.norm(block[:,:,10:13],axis=2).max(1)
    a=k0+calc.window(speed,spin,0,len(speed))[0]
    r=compare(x,a,k0)
    common=compare(x,original,k0)
    return dict(site=scene['id'],arm=arm,seen_ms=seen*20,zero_ms=(k0+1)*20,quiet_ms=a*20,delay_ms=(a-seen)*20,
           restart_ms=b*20,first_ms=20*(k0+begin) if len(delta) else None,
           last_ms=20*(k0+delta[-1]) if len(delta) else None,edited=len(delta),max_edit=edits.max(),
           wheel_effort=np.max(np.asarray(plant.effort)[:,0]),drift=int(stateful.drift),
           wheel_ff=np.max(abs(orders[1:,12:,2])),wheel_vel=np.max(abs(orders[1:,12:,1])),
           same_start_net=common['net'],same_confirm_net=common['confirmed'],common_ok=common['passed'],
           common_confirm_peak=common['confirmed_peak'],**r,
           body_sha=digest(x),mit_sha=digest(orders),sensors_sha=digest(np.asarray(sensors)))


def job(args):
    tmp,scene,row,arms=args
    site=scene['id']
    paths=prev.files(row);i=int(row['seen_ms'])//20
    k=i+int(row['cmd_zero_ms'])//20
    b=int(row['restart_ms'])//20
    a=i+int(row['quiet_ms'])//20
    with np.load(paths['trace']) as z:
        warm=z['warm'];cmd=z['command'][:b];mit=z['mit'][:b];ref=z['plant'][:b];obs=z['observations'][:b]
    require(cmd[k-1].any() and not cmd[k:].any() and not obs[i:b,17].any(),'rear hold')
    doc=json.loads(paths['log'].read_text())
    _,goal,h,_=doc['tasks'][int(obs[k-1,1])]
    with ExitStack() as stack:
        stack.enter_context(patch.dict(g.sim.gc.EXTRA,g.SURF))
        for mod,attr,val in ((g.hold_plant,'Hold',g.d.ramp.Ramp),(g.hold_plant,'mu',g.mu),(g.grade,'mu',g.mu)):
            stack.enter_context(patch.object(mod,attr,val))
        w,p=g.sim.setup(scene,'DW','sr9')
        require(g.physical(w,p,'DW','sr9')['angle']==-2.25,'plane')
        call=w.actor.step;watch=Bounded('ramp')
        def prefix(omega,down,q,v,u):
            y=call(omega,down,q,v,u)
            if j<0:return y if j< -80 else watch.apply(u,q[-4:],v[-4:],y)
            return mit[j].copy()
        w.actor.step=prefix
        for j in range(-160,k-1):
            _,hit=p.step(w,cmd[j] if j>=0 else np.zeros(3))
            truth=warm[j] if j<0 else ref[j]
            require(not hit and not hasattr(p,'issue') and np.array_equal(state(w)[:len(truth)],truth),'prehistory')
        cases=[]
        for arm in arms:
            r=rollout(w,p,obs,scene,goal,h,cmd,ref,mit,(k-1,b,i,a),arm)
            if arm=='base':require(r['quiet_ms']==a*20 and r['passed']==int(row['continuity']),'reference')
            cases.append(r)
            print(site,arm,*(round(r[k],4) for k in ['passed','delay_ms','confirmed_peak','net','confirmed','same_confirm_net','wheel_ff']),flush=True)
        with (tmp/(site+'.json')).open('x') as f:
            json.dump(cases,f,indent=2,allow_nan=False,default=lambda x:x.item())


def run(tmp,keys,arms):
    maps,rear=prev.inputs()
    tmp.mkdir()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(job,[(tmp,maps[k],rear[k],arms) for k in keys or sorted(rear)]))


def repeat(tmp):
    # Reuse a single integration for duplicate pilot and formal (site,profile) tuples.
    maps,rear=prev.inputs()
    tmp.mkdir()
    arms=tuple(dict.fromkeys(m for group in STAGES.values() for m in group))
    assert set(arms)==set(brake.CASES) and set(FORMAL)<=set(arms)
    with ProcessPoolExecutor(6) as pool:
        plan=[(tmp,maps[k],rear[k],arms if k in PILOT else FORMAL)
              for k in (*PILOT,*sorted(set(rear)-set(PILOT)))]
        list(pool.map(job,plan))


if __name__=='__main__':
    if sys.argv[2]=='repeat':
        repeat(Path(sys.argv[1]))
    else:
        run(Path(sys.argv[1]),sys.argv[3:] or (PILOT if sys.argv[2]=='first' else None),
             FIRST if sys.argv[2]=='first' else tuple(sys.argv[2].split(',')))
