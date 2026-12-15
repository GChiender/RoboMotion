"""Unchanged observation queue, motion, clock and review. Only map and stress fixture vary."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
from s2r_async import preflight
from s2r_detour import corrected,experiment as ex,restart
from s2r_detour.score import sha,read,load,require,run
from . import layout,field

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_vantage/main'
OLD=ex.OLD.parent/'盲口绕行01'
CONFIG={'shift':(.8,False),'turn':(1.,True),'both':(.8,True)}
write=ex.missions.write


def design():
    base,model=corrected.design()
    require(sha(OLD/'SHA256SUMS')=='320a26cb7ec4b7c123bc601cbe5fe5c3c9616f3983119f559eef5751be5b5048'
            and load(OLD/'复验/设计.json')==base,'detour reference')
    configurations={}
    for mode,(x,parallel) in CONFIG.items():
        home=[x,4.]
        plans={s:layout.plan(base['maps'][s],x,parallel) for s in run.SITES}
        maps={s:dict(v,start=home) if s in plans else v for s,v in base['maps'].items()}
        todo=[];reject=[]
        cond=dict(base['conditions'])
        for s,p in plans.items():
            require(p['cells']==base['closures'][s]['cells'],'changed area')
            for arm in ('avoid','around'):
                for k in ex.scenarios(arm):
                    (todo if p['legs'] else reject).append([s,arm+'_'+k,'lookout'])
            if mode=='both':
                for k,side in [('plus',1),('minus',-1)]:
                    name='avoid_'+k
                    trial=[s,name,'lookout']
                    if not p['legs']:
                        reject.append(trial)
                        continue
                    cond.setdefault(name,{})[s]=field.flank(maps[s],p['legs'][0],cond['matched'][s],side)
                    todo.append(trial)
        configurations[mode]=dict(base,layout=mode,home=home,maps=maps,closures=plans,conditions=cond,
          jobs=todo,rejected=reject,vantage={p.name:sha(p) for p in (Path(__file__),Path(layout.__file__),
                  Path(field.__file__),HERE/'plan.md')})
    return configurations,model


def job(args):
    root,model,cfg,s,name,a=args
    require([s,name,a] in cfg['jobs'],'not planned')
    with ex.context(cfg,s,name.split('_')[0]),patch.object(preflight,'Startup',restart.Reconfirm):
        return ex.missions.job(args)


def prepare(root,cfg,subset):
    todo=cfg['jobs'] if not subset else [subset]
    require(todo and all(x in cfg['jobs'] for x in todo),'invalid')
    root.mkdir()
    write(root/'设计.json',dict(cfg,jobs=todo))
    for s,name,a in todo:
        f=root/name/a/'mask/alert'
        if not f.exists():ex.e.previous.sim.tx.prepare(f,cfg['maps'])
    return todo


def launch(dest,n,spec=None):
    configurations,model=design()
    dest.mkdir()
    tasks={}
    with ProcessPoolExecutor(n) as pool:
        for mode,cfg in configurations.items():
            if spec and mode!=spec[0]:continue
            root=dest/mode
            todo=prepare(root,cfg,[*spec[1:],'lookout'] if spec else None)
            for key in todo:tasks[pool.submit(job,(root,model,cfg,*key))]=(mode,*key)
        require(tasks,'empty')
        bad=[]
        for f in as_completed(tasks):
            try:
                f.result()
                print('DONE',*tasks[f],flush=True)
            except Exception as exc:
                print('FAILED',tasks[f],repr(exc),repr(exc.__cause__),flush=True)
                bad.append(tasks[f])
    require(not bad,'failed '+str(bad))
    for folder in sorted(dest.iterdir()):
        jobs=load(folder/'设计.json')['jobs']
        write(folder/'回执.json',[load(folder/name/a/(s+'-run.json')) for s,name,a in jobs])


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
