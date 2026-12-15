"""Offline actuator-level interventions on free-running SR9. Never inject a measured state."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from s2r_still import real_extra,real
from s2r_jointpatrol import turn_sim as sim,turn_score
from s2r_still.real import require,sha,rms,table,fingerprint,save,MS
from .clock_math import plan,inject,DELAY
from .phase_math import event,drift
HERE=real.ROOT/'unit_tests/task_p30w_s2r_unseen/clock'
BRANCHES=('base','wheels','legs','all','diag','rest')
PIN='e45cfdd0f5de80943d90b82237a82fe077417739ec8873b355c3854fe13f533c'

def source(key):
    if key=='D12':
        _,r,a,_=sim.archive('D12')
        windows={e:m for e,p,m in real.phases(a['t'][1:],*real.turns.segments(r,a)) if p=='cruise'}
    else:
        require(key=='C184','key')
        r=real_extra.archive()
        cmd,ct=r['cmd'],r['cmd_t']
        on,off=ct[np.diff(cmd[:,2]!=0,prepend=False)]
        clock=real_extra.opening(r['raw_target_send_ns'],r['raw_target'],on-200*MS)
        _,_,template,_=sim.archive('CL2')
        a=dict(t=clock,names=template['names'],params=template['params'],cmd=dict(cmd=cmd,cmd_board_ns=ct))
        windows={'C184':(clock[1:]>=on+1000*MS)&(clock[1:]<off)}
    return r,a,windows

def integrate(key,arm,r,a,scratch):
    t=a['t']
    times=t[0]+np.arange(len(t)*40)*sim.STEP
    mt=r['raw_target_send_ns']
    order=[list(r['joint_names']).index(n) for n in a['names']]
    require([str(n).split('_')[1] for n in a['names']]==[g for g in ('hip','thigh','calf','foot') for _ in range(4)],'axes')
    idx=plan(times,mt)
    due=times[:,None]-DELAY
    assert np.all(mt[idx]<=due) and np.all(mt[idx+1]>due)
    raw=r['raw_target'][idx,np.array(order)[None,:],:6]
    require(np.isfinite(raw).all(),'target')
    recorded=np.empty_like(raw)
    pos=0
    free=sim.phase.independent
    def wrap(*args):
        runner=free(*args)
        np.testing.assert_array_equal(runner.delay[:,0]*sim.STEP,DELAY)
        prior=runner._advance
        def apply(mit,n):
            nonlocal pos
            for _ in range(n):
                value=inject(arm,mit,raw[pos])
                recorded[pos]=value
                prior(value,1)
                pos+=1
        runner._advance=apply
        return runner
    with patch.object(sim.prior.past,'HERE',scratch),patch.object(sim,'HERE',scratch):
        initial=sim.prior.inputs('D1' if key=='D12' else key,r,a)
        history=max(initial[k] for k in ('joint_ns','imu_ns','mit_ns','cmd_ns'))
        require(history<t[0],'opening')
        with patch.object(sim.phase,'independent',wrap):
            z=sim.integrate(a,initial,'base',None,None)
    require(pos==len(times) and not z['events'][:,4].any(),'no reset')
    if arm=='all':np.testing.assert_array_equal(raw,recorded)
    if arm in ('legs','wheels'):
        i=slice(12) if arm=='legs' else slice(12,16)
        np.testing.assert_array_equal(raw[:,i],recorded[:,i])
    if arm in ('diag','rest'):
        sign=np.array([1.,-1.,-1.,1.])
        field=recorded[:,12:,1]
        if arm=='diag':
            np.testing.assert_allclose(field@sign,raw[:,12:,1]@sign,atol=1e-10,rtol=0)
        else:
            diff=field-raw[:,12:,1]
            np.testing.assert_allclose(diff, diff[:,0,None]*sign,atol=1e-10,rtol=0)
    q=z['history'][:(len(t)-1)*40,3:7]
    angle=np.degrees(np.arccos(np.clip(1.-2.*(q[:,1]**2+q[:,2]**2),-1.,1.)))
    hits=np.flatnonzero(angle>30.)
    proof=dict(first30_ms=None if not len(hits) else float(hits[0]*.5),max_body_deg=float(angle.max()),raw_sha=fingerprint(mt[idx],raw),actuator_sha=fingerprint(recorded),
               max_age_ms=np.max(due-mt[idx])/MS,opening_ns=history,
               native_packets=np.unique(idx).size,steps=pos)
    return z,proof

def compute(job):
    key,arm=job
    r,a,windows=source(key)
    with TemporaryDirectory(dir=HERE) as scratch:
        z,proof=integrate(key,arm,r,a,Path(scratch))
    axes=[]
    summary=turn_score.whole(dict(sequence=key,arm=arm),z,r,a,axes)
    if arm=='base':
        if key=='D12':
            ref=real.free.original(key,'full')
            np.testing.assert_array_equal(z['history'][::40],ref['x'])
            np.testing.assert_array_equal(z['mit'],ref['mit'])
        else:
            before=json.loads((real.HERE/'正式/补段.json').read_text())
            for k in ('state_sha','mit_sha','sensor_sha','se2_sha'):require(summary[k]==before[k],k)
    t=a['t']
    data=real.score.aligned(r,dict(t=t,axes=a['names'],tick=z['tick'],x=z['history'][::40],mit=z['mit']))
    state=np.stack([data[k][1:] for k in ('actual','sim')])
    delta=state[1]-state[0]
    rows=[]
    for ev,mask in windows.items():
        local=state[:,mask]
        legs=local[:,:,8:12]@np.array([.25,-.25,-.25,.25])
        parts=event(t[1:][mask],legs,local[:,:,15])
        angles=np.array([p['angle'] for p in parts])
        end=(t[1:][mask][-1]-t[0])/MS
        ok=proof['first30_ms'] is None or proof['first30_ms']>end
        rows.append(dict(before30=int(ok),sequence=key,arm=arm,event=ev,n=mask.sum(),seconds=len(parts),
            rr_rmse=rms(delta[mask,15]),wheel_rmse=rms(delta[mask,12:]),gyro_z_rmse=rms(data['gyro'][1:,2][mask]),
            leg_rmse=rms(delta[mask,:12]),drift_cycle_s=drift(angles),leg_phase_rms=rms(angles),
            min_leg_amplitude=min(v['leg_min'] for v in parts),angle_start=angles[0],angle_end=angles[-1]))
    summary.update(proof,rr_rmse=rms(delta[:,15]),worst_leg=max(v['rmse'] for v in axes[:12]),
                   worst_wheel=max(v['rmse'] for v in axes[12:16]))
    print(key,arm,summary['wheel_rmse'],summary['yaw_rmse_deg'],flush=True)
    return summary,axes,rows

def run(folder):
    require(sha(real.HERE/'SHA256SUMS')==PIN,'control')
    for line in (real.HERE/'SHA256SUMS').read_text().splitlines():
        h,path=line.split('  ',1)
        require(sha(real.ROOT/path)==h,'reference')
    real.pins()
    tasks=[(key,arm) for key in ('D12','C184') for arm in BRANCHES]
    with ProcessPoolExecutor(3) as pool:
        jobs=list(pool.map(compute,tasks))
    summary,axes,rows=zip(*jobs)
    for group in (summary[:6],summary[6:]):
        for name in ('se2_sha','sensor_sha','raw_sha','opening_ns'):
            require(len({x[name] for x in group})==1,'input drift')
        require(len({x['actuator_sha'] for x in group})==6,'substitution')
    table(folder/'全程.csv',summary)
    table(folder/'逐轴.csv',sum(axes,[]))
    table(folder/'分段.csv',sum(rows,[]))
    save(folder/'版本.json',dict(device=False,independent=False,solver_ms=.5,
        baseline=PIN,urdf=real.SHA,plan=sha(HERE/'plan.md'),
        source={p.name:sha(p) for p in [*sorted(Path(__file__).parent.glob('clock*.py')),
                 Path(__file__).with_name('phase_math.py'),Path(sim.__file__),Path(turn_score.__file__)]}))
if __name__=='__main__':run(Path(sys.argv[1]))
