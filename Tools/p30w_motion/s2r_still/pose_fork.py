"""Fork an archived stand transition in the existing MuJoCo rig."""
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
from s2r_lighting import approach_source as archive
from s2r_lighting.settle_run import g, state, require
from .pose_eval import summarize


@contextmanager
def rig():
    with patch.object(g.hold_plant, 'Hold', g.d.ramp.Ramp), patch.dict(g.sim.gc.EXTRA, g.SURF), \
            patch.object(g.hold_plant, 'mu', g.mu), patch.object(g.grade, 'mu', g.mu):
        yield


def inputs(site, group, arm='lit'):
    p = archive.trace(arm, site, group)
    home = archive.VERSIONS[arm]/group
    scene = archive.load(home/'设计.json')['cases'][p.relative_to(home).parts[0]]['cfg']['maps'][site]
    doc = archive.load(p.with_name('review.json'))
    path = next(f for f in p.parents if f.name == 'lookout')/(site+'-raw.npz')
    with np.load(path) as logs, np.load(p) as z:
        return dict(scene=scene, tasks=doc['tasks'], records=z['plant'], command=z['command'],
                    obs=z['observations'], target=z['mit'], gz=logs['gz'][160:],
                    duration=logs['n'][160:], raw=logs['leg'][160:])


def start(src, first):
    w, p = g.sim.setup(src['scene'], 'DW', 'sr9')
    g.physical(w, p, 'DW', 'sr9')
    k = first-8
    require(k >= 1 and src['command'][first-1].any(), 'prehistory')
    r = src['records'][k-1]
    d = w.data
    d.qpos[:7], d.qpos[w.qi] = r[:7], r[13:29]
    d.qvel[:6], d.qvel[w.vi] = r[7:13], r[29:45]
    g.mj.mj_forward(w.model, d)
    w.previous = src['target'][k-1].copy()
    w.aged = (d.qvel[3:6].copy(), w.gravity(), d.qpos[w.qi], d.qvel[w.vi])
    call = w.actor.step
    def prior(*args):
        call(*args)
        return src['target'][j].copy()
    w.actor.step = prior
    for j in range(k, first):
        _, hit = p.step(w, src['command'][j])
        require(not hit, 'warm contact')
    w.actor.step = call
    p.effort.clear()
    return w, p
