"""Controlled delivery failures applied after generating the original noisy packets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from unittest.mock import patch

from s2r_rgb.inputs import require,sha,write
from s2r_rgb.unseen import unseen
from . import pose_drift as drift

SCHEDULES = ('single','every2','long')
MODES = ('sparse_plus','sparse_minus')


def keep(schedule,minute):
    return {'single':minute!=3,'every2':minute%2==0,'long':minute not in (2,3,4)}[schedule]


def job(item):
    root,scene,mode,schedule = item
    lost = []
    class Interrupted(drift.Stream):
        def anchor(self,q,tick):
            obs = super().anchor(q,tick)
            if obs is not None and not keep(schedule,tick//drift.PERIOD):
                lost.append(tick)
                return None
            return obs
    with patch.object(drift,'Stream',Interrupted):
        row = drift.once((scene,mode,root/schedule))
    return dict(schedule=schedule, lost_ticks=lost, **row)


def run(previous,root):
    plan = json.loads((previous/'plan.json').read_text())
    for name,digest in plan['code'].items():
        require(sha(Path(__file__).with_name(name))==digest,'source changed')
    lock=Path(json.loads((Path(plan['prior'])/'起点校准/plan.json').read_text())['lock'])
    require(sha(lock)==plan['reference']['frozen42.sha256'],'frozen list')
    for entry in lock.read_text().splitlines():
        digest,name=entry.split(maxsplit=1)
        require(sha(Path(name))==digest,'version mismatch')
    require(sha(Path(drift.unseen.__code__.co_filename))==plan['reference']['unseen.py'],'maps')
    plan.update(previous=str(previous.resolve()),schedules=SCHEDULES,modes=MODES,
                previous_runs=sha(previous/'runs.json'),policy='elapsed since last delivery >= 60000 ms')
    plan['code'][Path(__file__).name]=sha(Path(__file__))
    root.mkdir()
    write(root/'plan.json',plan)
    work=[]
    for schedule in SCHEDULES:
        for mode in MODES:
            (root/schedule/mode).mkdir(parents=True)
            work.extend((root,s,mode,schedule) for s in unseen())
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(job,work))
    write(root/'runs.json',rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
