"""Locked, paired evaluation on new simulated layouts. No training or scene-specific tuning."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
from .inputs import sha,require,write
from . import circuit,variant,audit

MODES=('base','center')
LEVELS=(.2,1.)


def design(scenes):
    require([s['id'] for s in scenes]==[f'P{i}' for i in range(37,43)],'unexpected maps')
    return [(s,mu,mode) for s in scenes for mu in LEVELS for mode in MODES]


def once(args):
    s,mu,mode,folder=args
    if mode=='base':
        return dict(**circuit.once((s,mu,folder,None)),mode='base',adjusted_ticks=0)
    return variant.once((s,mu,folder,mode))


def run(lock,stage):
    from . import unseen
    for line in lock.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(Path(name))==digest,'input changed')
    layouts=unseen.unseen()
    work=design(layouts)
    stage.mkdir()
    write(stage/'layouts.json',layouts)
    for mode in MODES:
        folder=stage/mode
        folder.mkdir()
        for mu in LEVELS:(folder/f'mu_{round(mu*100):03d}').mkdir()
        write(folder/'plan.json',dict(mode=mode,jobs=[(s['id'],mu) for s,mu,k in work if k==mode],
            inputs={p.name:sha(p) for p in [lock,Path(unseen.__file__),Path(__file__),
                 Path(variant.__file__),Path(circuit.__file__),stage/'layouts.json']}))
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows=list(pool.map(once,[(s,m,k,stage/k) for s,m,k in work]))
    for mode in MODES:
        group=[r for r in rows if r['mode']==mode]
        write(stage/mode/'summary.json',group)
        print(mode,sum(int(r['validated']) for r in group),len(group))


def score(stage,dest):
    from .unseen import unseen
    layouts=unseen()
    require(json.loads((stage/'layouts.json').read_text())==layouts,'map changed')
    dest.mkdir()
    write(dest/'layouts.json',layouts)
    for mode in MODES:
        print(mode)
        audit.run(stage/mode,dest/mode,[(s,mu) for s,mu,k in design(layouts) if k==mode])


if __name__=='__main__':
    {'run':run,'score':score}[sys.argv[1]](*map(Path,sys.argv[2:]))
