"""Test an added execution veto inside the offline, time-stepped patrol harness."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_blind import extension, runs
from s2r_blind.runs import e,run,require,sha,sim,write
from . import stage

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_watch/main'
OLD=runs.OLD.parent/'盲口观察01'
FAMILIAR=extension.cases(True)
EXTRA=('delayed','reopen')
ARMS=('control','watch')


def design(arm):
    require(arm in ARMS,'arm')
    cfg,model=extension.design(True)
    require(sha(OLD/'SHA256SUMS')=='1429e3801c0dc3c8e763d68704a6cff26d3fb0786e9c6a81474665f70a0ec4f7'
            and cfg==e.receipts.read(OLD/'候位/设计.json'),'reference')
    cfg.update(arm=arm,watch_files={p.name:sha(p) for p in (Path(__file__),Path(stage.__file__),HERE/'plan.md')})
    for site in run.SITES:
        z=sha256(('post-bay-v1-'+site).encode()).digest()
        for kind in EXTRA:
            base=cfg['conditions']['open'][site]
            mask=kind=='reopen'
            onset=3831+z[1]*5 if mask else 3071+z[0]*11
            cfg['conditions'].setdefault(kind,{})[site]=dict(base,condition=kind,start=onset-base['at'],
                  shade=328+z[2] if mask else -1,lift=1031+z[3]*2 if mask else -1)
    cfg['jobs']=[[s,k,'lookout'] for k in ((FAMILIAR if arm=='watch' else ())+EXTRA) for s in run.SITES]
    return cfg,model


def job(args):
    dest,model,cfg,s,k,a=args
    if cfg['arm']=='control':
        return extension.job(args)
    gate=stage.Gate(cfg['home'])
    rows=[]
    class Wait(sim.Sensors):
        def update(self,t,w,m,goal,trigger):
            value=super().update(t,w,m,goal,trigger)
            if value is None or gate.release is not None:
                return value
            est,gz,v,raw,ok=value
            x,y,h=self.history[t][1]
            seen=dict(xy=[x,y],yaw=h,still=bool(m.stop),healthy=bool(not m.fault and m.connected),
                     range_ms=self.extra.stamp,age_ms=v['age_ms'],serial=v['serial'],
                     free=bool(self.clear and not v['block']),blocked=bool(m.blocked),ok=bool(ok))
            allowed=gate.sample(t,**seen)
            rows.append(dict(t=t,**seen,phase=gate.phase,arrival=gate.arrival,since=gate.since,allowed=allowed))
            if gate.phase=='review' and not m.fault:m.trip('bay_observation')
            return est,gz,v,raw,allowed
    with patch.object(sim,'Sensors',Wait):
        item=extension.job(args)
    require(rows,'no observation')
    write(dest/k/a/(s+'-gate.json'),rows)
    return item


def launch(dest,n,arm,subset=None):
    with patch.object(runs,'design',lambda:design(arm)),patch.object(runs,'job',job):
        runs.launch(dest,n,subset)


if __name__=='__main__':
    target,n,arm,*spec=sys.argv[1:]
    launch(Path(target),int(n),arm,[[*spec,'lookout']] if spec else None)
