"""Free-running model clock sensitivity. Only SE2 and historical initialization reach the plant."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
from . import clock_roll as ref
from .clock_roll import sim,turn_score,real,sha,require,fingerprint,table,save,rms,MS
from .cadence_math import schedule,ARMS,LEFT,RIGHT
from .phase_math import event,drift

HERE=ref.HERE.parent/'cadence'
PH=HERE.parent/'phase'
PIN={'phase':'d6f42fdb6aeddac34a4f6fd1d227f8215dea318797ad9d7ebd3e64682f3e7375',
     'clock':'6c0e4199827a3049aacd2867deaf77cf760bb7caeb1022c788d1792f6511c3c1'}
PLAN='a55a93e0287276d27347e8ba24bfe9766b58f39f29128ac2b2edb91a3bb91052'
GATES=('leg_rmse','wheel_rmse','rr_rmse','gyro_rmse','tilt_deg','yaw_rmse_deg')


def check():
    for family,h in PIN.items():
        manifest=HERE.parent/family/'SHA256SUMS'
        require(sha(manifest)==h,'prior '+family)
        for line in manifest.read_text().splitlines():
            digest,path=line.split('  ',1)
            require(sha(real.ROOT/path)==digest,path)
    require(sha(HERE/'plan.md')==PLAN,'plan')
    d={row['event']:float(row['leg_drift']) for row in real.load_rows(PH/'正式/漂移.csv')
       if row['event'] in ('D1L','D1R') and row['field']=='feedback' and row['axis']=='RR'}
    require(d==dict(D1L=LEFT,D1R=RIGHT),'D1 calibration')
    return real.pins()


def integrate(a,initial,arm,scratch):
    free=sim.phase.independent
    records=[]
    def prepare(cmd,clock,lag,params):
        require(lag==1450 and set(cmd)=={'cmd','cmd_board_ns'},'causal input')
        runner=free(cmd,clock,lag,params)
        query=runner.ticks-lag*1000
        j=cmd['cmd_board_ns'].searchsorted(query,side='right')-1
        require(min(j)>=0 and np.all(cmd['cmd_board_ns'][j]<=query),'command deadline')
        v=sim.phase.policy_clock.full_request(cmd,runner.ticks,lag)
        np.testing.assert_array_equal(v,cmd['cmd'][j])
        before=runner.fire.copy()
        np.testing.assert_array_equal(schedule(runner.walking,v,0.),before)
        runner.fire=schedule(runner.walking,v,ARMS[arm])
        require(np.all(runner.fire[1:][np.diff(runner.walking)]),'mode edges')
        records.append((runner,before,v))
        return runner
    with patch.object(sim,'HERE',scratch),patch.object(sim.phase,'independent',prepare):
        z=sim.integrate(a,initial,'base',None,None)
    (runner,base,v),=records
    flags=runner.fire
    ix=np.flatnonzero(flags)
    diff=np.flatnonzero(flags!=base)
    require(bool(len(diff))==(arm!='base'),'treatment')
    first=int(diff[0]) if len(diff) else len(flags)
    np.testing.assert_array_equal(z['sensor'][:,0],3+20*ix)
    np.testing.assert_array_equal(z['tick'],runner.ticks)
    np.testing.assert_array_equal(z['mit'][1:][~flags[1:]],z['mit'][:-1][~flags[1:]])
    require(not z['events'][:,4].any(),'state reinjection')
    steps=np.diff(ix)
    require(np.all((steps>=1)&(steps<=3)),'timing bound')
    ticks=z['tick']
    report=dict(count=len(ix),gap10=int(sum(steps==1)),gap20=int(sum(steps==2)),gap30=int(sum(steps==3)),
             fire_sha=fingerprint(ticks,flags),request_sha=fingerprint(ticks,v),
             first_change_ms=None if not len(diff) else (ticks[first]-a['t'][0])/MS)
    return z,report,first,ix


def score(key,arm,a,r,windows,z,proof):
    axes=[]
    info=turn_score.whole(dict(sequence=key,arm=arm),z,r,a,axes)
    if arm=='base':
        saved,=[row for row in real.load_rows(ref.HERE/'正式/全程.csv') if row['sequence']==key and row['arm']=='base']
        require(all(info[k]==saved[k] for k in ('state_sha','mit_sha','sensor_sha','se2_sha')),'baseline trace')
    t=a['t']
    data=real.score.aligned(r,dict(t=t,axes=a['names'],tick=z['tick'],x=z['history'][::40],mit=z['mit']))
    state=np.stack([data[k][1:] for k in ('actual','sim')])
    error=state[1]-state[0]
    q=z['history'][:(len(t)-1)*40,3:7]
    tilt=np.degrees(np.arccos(np.clip(1.-2.*(q[:,1]**2+q[:,2]**2),-1.,1.)))
    hits=np.flatnonzero(tilt>30.)
    info.update(proof,rr_rmse=rms(error[:,15]),max_body_deg=tilt.max(),first30_ms=hits[0]*.5 if len(hits) else None,
        worst_leg=max(v['rmse'] for v in axes[:12]),worst_wheel=max(v['rmse'] for v in axes[12:16]))
    parts=[]
    for name,mask in windows.items():
        s=state[:,mask]
        leg=s[:,:,8:12]@np.array([.25,-.25,-.25,.25])
        periods=event(t[1:][mask],leg,s[:,:,15])
        angle=np.array([p['angle'] for p in periods])
        g=data['gyro'][1:][mask]
        parts.append(dict(sequence=key,arm=arm,event=name,count=int(mask.sum()),n_windows=len(periods),
            leg_rmse=rms(error[mask,:12]),wheel_rmse=rms(error[mask,12:]),rr_rmse=rms(error[mask,15]),
            gyro_rmse=rms(g),tilt_deg=rms(data['tilt'][1:][mask]),yaw_rmse_deg=rms(data['yaw'][1:][mask]),
            drift=drift(angle),start_cycle=angle[0],end_cycle=angle[-1],
            min_amp=min(p['leg_min'] for p in periods),phase_rms=rms(angle)))
    return info,axes,parts


def simulate(key):
    r,a,windows=ref.source(key)
    out=[]
    clock=[]
    with TemporaryDirectory(dir=HERE) as scratch:
        scratch=Path(scratch)
        with patch.object(sim.prior.past,'HERE',scratch):
            initial=sim.prior.inputs('D1' if key=='D12' else key,r,a)
        history=max(initial[k] for k in ('joint_ns','imu_ns','mit_ns','cmd_ns'))
        require(history<a['t'][0],'history')
        for arm in ARMS:
            z,proof,first,ix=integrate(a,initial,arm,scratch)
            if arm=='base':
                orig=z
            else:
                np.testing.assert_array_equal(z['shaped'],orig['shaped'])
                np.testing.assert_array_equal(z['mit'][:first],orig['mit'][:first])
                step=3+first*20
                np.testing.assert_array_equal(z['history'][:step+1],orig['history'][:step+1])
            proof['latest_initial_ns']=history
            proof['physics_steps']=len(z['history'])
            out.append(score(key,arm,a,r,windows,z,proof))
            times=z['tick'][ix]
            clock.extend(dict(sequence=key,arm=arm,at_ns=times[j],dt_ms=(times[j]-times[j-1])/MS)
                         for j in range(1,len(times)) if times[j]-times[j-1]!=20*MS)
            print(key,arm,'integrated',flush=True)
    for k in ('se2_sha','request_sha','physics_steps','latest_initial_ns'):
        require(len({v[0][k] for v in out})==1,k)
    return out,clock


def run(dest):
    pins=check()
    with ProcessPoolExecutor(2) as pool:
        batches=list(pool.map(simulate,('D12','C184')))
    summaries,axes,parts=zip(*(f for group,_ in batches for f in group))
    table(dest/'全程.csv',summaries)
    table(dest/'分段.csv',sum(parts,[]))
    table(dest/'逐轴.csv',sum(axes,[]))
    table(dest/'非标准间隔.csv',sum([v for _,v in batches],[]))
    gate={arm:[] for arm in list(ARMS)[1:]}
    for pairs,clock in batches:
        baseline,_,windows=pairs[0]
        for info,_,test in pairs[1:]:
            name=info['sequence']
            reasons=gate[info['arm']]
            reasons.extend(name+':'+k for k in GATES if info[k]>baseline[k])
            if info['first30_ms'] is not None:
                reasons.append(name+':tilt30')
            for row,b in zip(test,windows,strict=True):
                require(row['event']==b['event'],'event pairing')
                if row['rr_rmse']>b['rr_rmse']:
                    reasons.append(row['event']+':rr')
    require(check()==pins,'drift')
    save(dest/'版本.json',dict(device=False,independent=False,simulated=True,plan=PLAN,prior=PIN,
            pins=pins,actions=ARMS,calibration=[LEFT,RIGHT],gates=gate,
            files={f.name:sha(f) for f in [*sorted(Path(__file__).parent.glob('cadence*.py')),Path(sim.__file__),
                    Path(sim.phase.__file__),Path(turn_score.__file__)]}))

if __name__=='__main__':
    run(Path(sys.argv[1]))
