"""Independent remaining-layout run. No re-selection or changes to the handoff."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import brake
from .brake import require,sha,load,write,ex,ROOT,BASE

LOCK='37c21dc2be356a74eeb093a7ee343a507b054528bec79d1b7153d5c281cf3a7d'


def extension(jobs):
    all_jobs=[j for j in jobs if j[:2]==['standard','medium']]
    expected={('standard','medium',f'U{i}',k,'lookout') for i in range(801,833) for k in brake.KINDS}
    if len(all_jobs)!=96 or set(map(tuple,all_jobs))!=expected:
        raise ValueError('complete matrix required')
    pilot=brake.selected(all_jobs)
    return [j for j in all_jobs if j not in pilot]


def inputs():
    pilot=ROOT/'正式/回执.json'
    require(sha(pilot)==LOCK,'pilot lock')
    lock=load(pilot)
    d,spec=brake.inputs()
    require(lock['inputs']==sha(ROOT/'三维/设计.json') and lock['receipt']==sha(ROOT/'三维/回执.json')
            and load(ROOT/'三维/设计.json')==spec and
            all(sha(pilot.parent/k)==v for k,v in lock['tables'].items()),'pilot evidence')
    return d,dict(spec,pilot=LOCK,jobs=extension(load(BASE/'设计.json')['jobs']),
                  runner=sha(Path(__file__)),extra_plan=sha(ROOT/'扩展/plan.md'))


def launch(root,workers):
    require(1<=workers<=10 and root.name=='三维' and not root.exists(),'workers or root')
    d,spec=inputs()
    root.mkdir()
    write(root/'设计.json',spec)
    model=ex.study.model()
    for j in spec['jobs']:
        path=ex.old.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not path.exists():
            ex.study.runs.e.previous.sim.tx.prepare(path,d['cfg']['maps'])
    print('pilot',LOCK,'tasks',len(spec['jobs']),'workers',workers,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(brake.run,[(root,model,d,j) for j in spec['jobs']]))
    require(inputs()==(d,spec),'plan changed')
    write(root/'回执.json',rows)


if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]))
