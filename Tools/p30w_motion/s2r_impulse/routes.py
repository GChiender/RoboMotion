"""Offline three-stop mission, only after checking the baseline and frozen local fit."""
from pathlib import Path
import sys
from unittest.mock import patch

BASE=[8]*4+[0]*12
SHIFT=BASE[:12]+[8]*4

def schedule(current,previous):
    if current.shape!=(16,6) or previous.shape!=current.shape:raise ValueError('MIT')
    first=current.copy()
    first[:4]=previous[:4]
    first[12:]=previous[12:]
    return [(first,0,8),(current,8,40)]

def trial(root,site):
    from s2r_waitstation import scene
    from s2r_traction.hold_plant import Plant
    from .grid import load
    from .context import HERE
    from s2r_async import ground
    require=scene.require
    require(load(HERE/'标定')[0]==(4,0) and site in scene.SITES,'unregistered scenario')
    original=Plant.intervals
    physical=ground.physical

    class Stress(scene.base.Friction):
        def prepare(self,*args,**kwargs):
            w,p=super().prepare(*args,**kwargs)
            require(p.intervals.__func__ is intervals,'unexpected schedule')
            self.plant=p
            self.world=w
            return w,p

        def record(self):
            require(self.plant.lag and self.plant.delay==list(self.world.delay)==SHIFT and
                    self.plant.cycles*40==self.steps,'changing schedule')
            return dict(super().record(),extra_wheel_steps=8,step_s=.0005,cycles=self.plant.cycles)

    def intervals(p,w,mit):
        if not p.lag:
            yield from original(p,w,mit)
            return
        require(p.delay==list(w.delay)==SHIFT and w.steps==p.cycles,'missed interval')
        p.cycles+=1
        early,late=schedule(mit,w.previous)
        yield early
        # The inherited braking diagnostic assumes a switch at step 11.
        # Select the current phase for the whole [8,40) interval.
        p.lag=False
        try:yield late
        finally:p.lag=True

    def setup(w,p,surface,model):
        meta=physical(w,p,surface,model)
        require(meta['delay_substeps']==list(w.delay)==list(p.delay)==BASE and not p.lag and
                w.model.opt.timestep==.0005 and not w.steps,'base physics')
        w.delay[-4:]=[8]*4
        p.delay=SHIFT.copy()
        p.lag=True
        p.cycles=0
        return dict(meta,delay_substeps=w.delay.tolist(),extra_wheel_ms=4.)

    with patch.object(scene.base,'Friction',Stress),patch.object(Plant,'intervals',intervals),patch.object(ground,'physical',setup):
        scene.single(root,'ok',site)
if __name__=='__main__':trial(Path(sys.argv[1]).resolve(),sys.argv[2])
