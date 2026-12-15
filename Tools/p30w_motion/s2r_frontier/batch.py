"""Offline paired missions. Freeze inputs before seeing either arm."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
from s2r_margin import reserve,common,experiment,late
from s2r_margin.late import t,m,require
from . import age

PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_frontier/main/plan.md'
MODES={'base':(0,False),'straight':(0,True),**{k+str(ms):(ms,k=='sync') for ms in (40,100,200) for k in ('raw','sync')}}

def trials(part,maps):
    if part=='历史':
        return [(s,'sr9',kind) for s in experiment.PROBES for kind in list(MODES)[2:]]
    if part=='新图':
        return [(s,d,k) for s in sorted(maps) for d,ks in [('sr9',('base','straight','raw100','sync100')),
                         ('fit1',('base','straight'))] for k in ks]
    raise ValueError('unknown experiment')

def arm(kind):
    return 'base' if kind=='base' else 'late'

def execute(job):
    o,root,s,d,kind=job
    a=arm(kind)
    args=(o,root/kind,s,d,a,'normal')
    if kind=='base':return experiment.run_task(args)
    if kind=='straight':return common.one(args)
    with patch.object(reserve,'Reserve',age.delayed(*MODES[kind])):
        return late.run(args)

def dataset(o,part):
    old,_,_,_,info=t.inputs(o)
    hashes={scene['hash'] for scene in old.values()}
    require(len(old)==len(hashes)==124,'reference')
    code=[Path(__file__),PLAN,*[Path(x.__file__) for x in (age,experiment,common,reserve,late)]]
    if part=='历史':
        maps={k:old[k] for k in experiment.PROBES}
    else:
        from . import map_build
        code.append(Path(map_build.__file__))
        maps=map_build.generate(o)
        require(sorted(maps)==['F%02d'%n for n in range(1,33)],'new group')
        for s,scene in maps.items():
            key=t.g.footprint(scene['size'],scene['boxes'])
            require(key==scene['hash'] and scene['id']==s and key not in hashes,'duplicate geometry')
            hashes.add(key)
    jobs=trials(part,maps)
    require(len(jobs)==len(set(jobs))==(60 if part=='历史' else 192),'incomplete schedule')
    return maps,dict(jobs=[list(j) for j in jobs],noise=info['noise'],part=part,offline=True,
             reference=m.sha(o/'视觉/停靠裕量01/SHA256SUMS'),controller=info['old'],
             code={str(p.relative_to(t.g.ROOT)):m.sha(p) for p in code})

def run(o,root,part,n):
    require(1<=n<=24,'workers')
    maps,plan=dataset(o,part)
    jobs=plan['jobs']
    root.mkdir()
    m.write(root/'地图.json',maps)
    for kind in sorted(set(j[-1] for j in jobs)):
        f=experiment.paths(root/kind,'normal',arm(kind))
        (f/'DW/ramp').mkdir(parents=True)
        m.write(f/'地图.json',maps)
    m.write(root/'冻结.json',plan)
    print('sealed',len(jobs),m.sha(root/'冻结.json'),flush=True)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(execute,[(o,root,*j) for j in jobs]))
    m.write(root/'完成.json',results)
    print('done',len(results))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
