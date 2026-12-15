"""Rerun every patrol with a latched review on the first non-normal panel."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from . import sites,panel_loop
from .sites_run import offline
from s2r_jointloop import mission as m


def validate(ids):
    names={f'P{i:02}' for i in (*range(1,49),*range(65,77))}
    m.require(len(ids)==len(names) and set(ids)==names,'unexpected room index')


def rooms():
    extra=sites.layouts()
    sites.validate(extra)
    collection=m.scenes()+m.extra()+m.unseen()+m.layouts()+extra
    validate([x['id'] for x in collection])
    return collection


def run(out):
    offline()
    maps=rooms()
    out.mkdir()
    (out/'natural').mkdir()
    jobs=[(out,s,model,'natural') for s in maps for model in ('sr9','fit1')]
    sources=[Path(__file__),Path(panel_loop.__file__),Path(sites.__file__),Path(m.__file__),
             Path(__file__).with_name('panel.py'),Path(__file__).parents[3]/'unit_tests/task_p30w_s2r_initial/state/plan.md']
    m.write(out/'design.json',dict(rooms=maps,jobs=[(s['id'],k)for _,s,k,_ in jobs],
            code={p.name:m.sha(p) for p in sources}))
    with ProcessPoolExecutor(max_workers=6) as workers:
        results=list(workers.map(panel_loop.run_one,jobs))
    m.write(out/'results.json',results)
    print(len(results),'trajectories complete')


if __name__=='__main__':run(Path(sys.argv[1]))
