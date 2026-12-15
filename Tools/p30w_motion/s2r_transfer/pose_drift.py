"""Synthetic linearly drifting map pose and optional bounded external measurements."""
import math
import random
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import pose_sim
from .pose import BIAS, LAG, offset
from .pose_dock import align
from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from patrol30.body import heading

PERIOD = 3000
SPAN = 13500
MODES = ('dock_plus','dock_minus','sparse_plus','sparse_minus')


class Stream:
    """The simulated sensor alone can read delayed physical state."""

    def __init__(self, seed, sparse):
        self.sparse = sparse
        self.rng = random.Random(seed)
        self.references = {}

    def inject(self, q, tick, sign):
        return offset(q, *(sign*(1.+tick/SPAN)*b for b in BIAS))

    def anchor(self, q, tick):
        if not self.sparse or tick==0 or tick%PERIOD:
            return None
        angle = self.rng.uniform(-math.pi,math.pi)
        return offset(q,.010*math.cos(angle),.010*math.sin(angle),self.rng.uniform(-.35,.35))

    def observe(self, history, lag, sign):
        tick = len(history)-80
        require(tick>=0 and lag==LAG and sign in (-1,1),'invalid clock')
        q = history[-1-lag]
        ref = self.anchor(q,tick)
        if ref is not None:
            self.references[tick] = [ref[0],ref[1],heading(ref)]
        return self.inject(q,tick,sign)


def estimator(available):
    """Read only the current packet. No drift sign, velocity or model state is available."""
    def initialize(start, first):
        apply = align(start,first)
        tick = 0
        def correct(packet):
            nonlocal tick,apply
            if tick in available:
                x,y,yaw = available[tick]
                args = (x-packet[0], y-packet[1], math.degrees(math.remainder(yaw-heading(packet),2*math.pi)))
                apply = lambda p: offset(p,*args)
            tick += 1
            return apply(packet)
        return correct
    return initialize


def once(job):
    scene, mode, root = job
    sid = scene['id']
    folder = root/mode
    seed = 20261212+int(sid[1:])
    sensor = Stream(seed, mode.startswith('sparse'))
    sign = 1 if mode.endswith('plus') else -1
    with patch.object(pose_sim,'pose_at',sensor.observe):
        r = pose_sim.trial(scene,folder,LAG,sign,calibrate=estimator(sensor.references))
    print(mode,sid,r['reason'],r['accepted'],r['actions'],r['sim_s'], flush=True)
    return dict(mode=mode,id=sid,seed=seed,references=sensor.references,
                trajectory=sha(folder/f'{sid}.npz'), decision=sha(folder/f'{sid}.json'))


def run(prior,root):
    plan = json.loads((prior/'起点校准/plan.json').read_text())
    here = Path(__file__).resolve().parent
    for name,expected in plan['code'].items():
        require(sha(here/name)==expected, 'pose code changed')
    frozen = Path(plan['lock'])
    require(sha(frozen)==plan['reference']['frozen42.sha256'],'reference')
    for row in frozen.read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        require(sha(Path(name))==expected, 'frozen source changed')
    layouts = unseen()
    require(layouts == json.loads((Path(plan['source'])/'layouts.json').read_text()),'changed geometry')
    root.mkdir()
    for mode in MODES:
        (root/mode).mkdir()
    write(root/'plan.json',dict(prior=str(prior.resolve()),reference=plan['reference'],
          code={**plan['code'],Path(__file__).name:sha(Path(__file__))},modes=MODES,
          bias_m_deg=BIAS,drift_m_deg_per_span=BIAS,timestep_ms=20,
          span_ticks=SPAN,lag_ticks=LAG,sparse_ticks=PERIOD,mu=1.,ref_xy_m=.01,ref_yaw_bound_deg=.35,
          reference_record='runs.json: tick at delivery -> [x_m, y_m, yaw_rad] from tick-6'))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(once,[(s,m,root) for m in MODES for s in layouts]))
    write(root/'runs.json',rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
