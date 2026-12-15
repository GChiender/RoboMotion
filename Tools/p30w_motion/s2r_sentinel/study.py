"""Run offline stress tests, distinct from the strict dispatch check."""
import sys
from pathlib import Path
from unittest.mock import patch
from s2r_vantage import study as base
from s2r_detour.score import sha,load,require,run
from . import track

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_sentinel/main'
OLD=base.OLD.parent/'绕行观察01'
LAGS=(0,600,1000,1400,1500,1600,1700,1800,2000)
SIDES=('plus','minus')


def design():
    configs,model=base.design()
    config=configs['both']
    require(sha(OLD/'SHA256SUMS')=='9ec3cb72d9cfc1306b337d829f97b64952c0a18f0b7676e9fb044c76e0fcb590'
            and config==load(OLD/'路线/both/设计.json'),'old route')
    schedule=[]
    conditions=dict(config['conditions'])
    jobs=[]
    for site in run.SITES:
        available=bool(config['closures'][site]['legs'])
        for side in (*SIDES,'clear'):
            if available:
                prev=conditions['avoid_'+side][site]
                cap=track.cap(config['maps'][site],prev) if side!='clear' else 0
            else:cap=None
            grid=[('wide',n) for n in LAGS]+[('native',cap),('screen',cap)] if side!='clear' else [('wide',0)]
            for mode,want in grid:
                n=min(want,cap) if available else None
                k='avoid_'+side+mode[0].upper()+str(n) if available else ''
                rec=[site,k,'lookout']
                schedule.append(dict(site=site,side=side,sensor=mode,cap_ms=cap,requested_ms=want,
                         applied_ms=n,kind=k,decision=('no_route' if not available else
                         'short' if want>cap else 'exact'),repeat=available and rec in jobs))
                if available and rec not in jobs:
                    jobs.append(rec)
                    conditions.setdefault(k,{})[site]=dict(prev,lead=n,sensor=mode)
    return dict(config,jobs=jobs,conditions=conditions,schedule=schedule,rejected=[],
           sentinel={p.name:sha(p) for p in (Path(__file__),Path(track.__file__),HERE/'plan.md')}),model


def job(args):
    root,model,cfg,site,k,a=args
    scene=cfg['maps'][site]
    mode=cfg['conditions'][k][site]['sensor']
    anchor=track.frame(cfg,site)
    with patch.object(base.ex.runs.world,'cross',track.cross),patch.object(
         base.ex.sector,'visible',lambda pose,point:track.observed(scene,anchor,mode,pose,point)):
        return base.job(args)


def launch(dest,n,spec):
    cfg,model=design()
    runs=base.ex.runs
    print('PLAN',len(cfg['schedule']),len(cfg['jobs']),flush=True)
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(dest,n,[[*spec,'lookout']] if spec else None)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
