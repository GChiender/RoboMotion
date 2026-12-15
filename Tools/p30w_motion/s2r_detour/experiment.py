"""Closed-loop tests against the exact delayed-crossing clock, no device access."""
import sys
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from patrol30 import mission
from s2r_watch import phase,missions,order
from s2r_watch.missions import runs,e,require,sha,run
from s2r_impact import sector
from . import planning,approach

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_detour/main'
OLD=missions.OLD.parent/'候位调度01'
ARMS=('avoid','front','broad','around')
BYPASS=('avoid','around')
EARLY=('front','broad','around')


def scenarios(arm):
    require(arm in ARMS,'unknown branch')
    return list(phase.SHIFT)+(['clear'] if arm=='avoid' else [])


def design():
    cfg,model=phase.design('match')
    require(sha(OLD/'SHA256SUMS')=='84e43a5426b89266be7ac8bc736ccb6c58753a4f801ea3e2b8a1d620875e881b'
            and cfg==e.receipts.read(OLD/'match/设计.json'),'clock or map mismatch')
    plans={s:planning.prepare(cfg['maps'][s]) for s in run.SITES}
    wider={s:planning.prepare(cfg['maps'][s],12) for s in run.SITES}
    jobs=[];rejected=[]
    for arm in ARMS:
        for k in scenarios(arm):
            name=arm+'_'+k
            cfg['conditions'][name]=cfg['conditions'][k]
            for s in run.SITES:
                blocked=arm in BYPASS and plans[s]['status']=='REVIEW'
                (rejected if blocked else jobs).append([s,name,'lookout'])
    cfg.update(branch='detour',jobs=jobs,closures=plans,wider=wider,rejected=rejected,
        changes={p.name:sha(p) for p in (Path(__file__),Path(planning.__file__),Path(approach.__file__),
                        Path(order.__file__),Path(phase.__file__),HERE/'plan.md')})
    return cfg,model


def context(cfg,s,arm):
    st=ExitStack()
    try:
        if arm in BYPASS:
            expected=cfg['closures'][s]
            require(expected['status']=='SIMULATE' and expected['legs'],'no route')
            def itinerary(scene):
                require(scene['id']==s and all(scene[k]==cfg['maps'][s][k] for k in ('size','boxes','start','points')),'map')
                return expected['legs']
            st.enter_context(patch.object(mission,'itinerary',itinerary))
        if arm in EARLY:st.enter_context(patch.object(runs.world,'cross',approach.cross))
        if arm=='broad':st.enter_context(patch.object(sector,'visible',approach.wide))
        st.enter_context(patch.object(runs.world,'MS',phase.MS))
        st.enter_context(patch.object(missions.stage,'Gate',order.OrderedGate))
        return st
    except BaseException:
        st.close()
        raise


def job(args):
    root,model,cfg,s,name,a=args
    arm,k=name.split('_')
    require([s,name,a] in cfg['jobs'] and k in scenarios(arm),'job')
    with context(cfg,s,arm):return missions.job(args)


def launch(dest,n,spec):
    cfg,model=design()
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(dest,n,[[*spec,'lookout']] if spec else None)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
