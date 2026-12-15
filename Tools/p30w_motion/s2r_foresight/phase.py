"""Causal model-clock study on D12 and C184. One initialization and SE2 only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import numpy as np
from s2r_unseen import cadence as previous
from s2r_unseen.cadence import require,sim,ref,real,sha,MS,save,table,fingerprint,GATES
from .phase_math import schedule,ARMS
from .phase_signal import review

HERE=real.ROOT/'unit_tests/task_p30w_s2r_foresight/phase'
PIN='ba0faa687d9e37044b98f371ed6f29d8ca6aae60e5e5b916c7fea346ee6c4af0'
PLAN='6161da8703f17dd07e4e0ae4eb9fd45bbb6430d2a25f162dccc905a145fdcbbe'


def check():
    manifest=previous.HERE/'SHA256SUMS'
    require(sha(manifest)==PIN and sha(HERE/'plan.md')==PLAN,'freeze')
    for line in manifest.read_text().splitlines():
        digest,path=line.split('  ',1)
        require(sha(real.ROOT/path)==digest,path)
    return previous.check()


def run_new(a,initial,arm,scratch):
    original=sim.phase.independent
    jobs=[]
    def prepare(cmd,t,lag,params):
        require(lag==1450 and set(cmd)=={'cmd','cmd_board_ns'},'input')
        runner=original(cmd,t,lag,params)
        v=sim.phase.policy_clock.full_request(cmd,runner.ticks,lag)
        k=cmd['cmd_board_ns'].searchsorted(runner.ticks-lag*1000)-1
        require(k.min()>=0,'prehistory')
        np.testing.assert_array_equal(v,cmd['cmd'][k])
        base=runner.fire.copy()
        runner.fire=schedule(runner.walking,v,arm)
        require(runner.fire[0] and runner.fire[1:][np.diff(runner.walking)].all(),'mode')
        jobs.append((runner.fire,base,fingerprint(runner.ticks,v)))
        return runner
    with patch.object(sim,'HERE',scratch),patch.object(sim.phase,'independent',prepare):
        z=sim.integrate(a,initial,'base',None,None)
    (fire,base,h),=jobs
    z['x']=z['history'][::40]
    np.testing.assert_array_equal(z['sensor'][:,0],3+20*np.flatnonzero(fire))
    np.testing.assert_array_equal(z['mit'][1:][~fire[1:]],z['mit'][:-1][~fire[1:]])
    require(not z['events'][:,4].any(),'no injections')
    return z,fire,base,h


def one(job):
    key,arm=job
    r,a,windows=ref.source(key)
    before,=[x for x in real.load_rows(previous.HERE/'正式/全程.csv') if x['sequence']==key and x['arm']=='base']
    with TemporaryDirectory(dir=HERE) as folder:
        with patch.object(sim.prior.past,'HERE',Path(folder)):
            initial=sim.prior.inputs('D1' if key=='D12' else key,r,a)
        latest=max(initial[k] for k in ('joint_ns','imu_ns','cmd_ns','mit_ns'))
        require(latest<a['t'][0] and latest==int(before['latest_initial_ns']),'prefix')
        z,fire,base,h=run_new(a,initial,arm,Path(folder))
    changes=np.flatnonzero(fire!=base)
    steps=np.diff(np.flatnonzero(fire))
    require(min(steps)>=1 and max(steps)<=3 and h==before['request_sha'],'input timing')
    first=int(changes[0]) if len(changes) else len(fire)
    proof=dict(latest_initial_ns=latest,request_sha=h,physics_steps=len(z['history']),count=int(sum(fire)),
        gap10=int(sum(steps==1)),gap20=int(sum(steps==2)),gap30=int(sum(steps==3)),
        fire_sha=fingerprint(z['tick'],fire),first_change_ms=(z['tick'][first]-a['t'][0])/MS if len(changes) else None)
    summary,axes,parts=previous.score(key,arm,a,r,windows,z,proof)
    require(summary['se2_sha']==before['se2_sha'] and fingerprint(z['tick'],base)==before['fire_sha'],'command')
    if not len(changes):
        require(all(summary[n]==before[n] for n in ('state_sha','mit_sha','sensor_sha')),'null effect')
    info,phases=review(key,arm,r,a,windows,z,fire)
    baseline=None
    if key=='D12':
        original=real.free.original(key,'full')
    else:
        original=None
    if arm=='cap':
        if original is None:
            require(not len(changes),'C184 control')
            original=z
        baseline=review(key,'base',r,a,windows,original,base)
    if original is not None:
        np.testing.assert_array_equal(original['mit'][:first],z['mit'][:first])
        stop=np.searchsorted(a['t'],z['tick'][first]) if len(changes) else len(a['t'])
        np.testing.assert_array_equal(original['x'][:stop],z['x'][:stop])
    print(key,arm,'integrated',flush=True)
    return summary,parts,axes,info,phases,baseline


def run(out):
    old=check()
    keys=('D12','C184')
    jobs=[(k,b) for k in keys for b in ARMS]
    with ProcessPoolExecutor(3) as pool:
        records=list(pool.map(one,jobs))
    gates={k:[] for k in ARMS}
    for row,parts,axes,events,phases,base in records:
        seq,arm=row['sequence'],row['arm']
        reference,=[x for x in real.load_rows(previous.HERE/'正式/全程.csv') if x['sequence']==seq and x['arm']=='base']
        fail=gates[arm]
        fail.extend(seq+':'+k for k in GATES if row[k]>float(reference[k]))
        if row['first30_ms'] is not None:
            fail.append(seq+':tilt30')
        for v in parts:
            b,=[x for x in real.load_rows(previous.HERE/'正式/分段.csv') if x['event']==v['event'] and x['arm']=='base']
            if v['rr_rmse']>float(b['rr_rmse']):
                fail.append(v['event']+':rr')
    table(out/'全程.csv',[r[0] for r in records])
    for j,name in enumerate(['持续','逐轴','换向','相位'],1):
        rows=sum([r[j] for r in records],[])
        if j>=3:
            rows=sum([r[5][j-3] for r in records if r[5] is not None],[])+rows
        table(out/(name+'.csv'),rows)
    require(check()==old,'source drift')
    save(out/'版本.json',dict(plan=PLAN,previous=PIN,inputs=old,sim_only=True,live=False,
        releases=False,independent=False,arms=list(ARMS),gate_failures=gates,
        source={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('phase*.py'))}))

if __name__=='__main__':
    run(Path(sys.argv[1]))
