"""Isolated trial of a 5.5 ms wheel command delay in the frozen C05_v100 inspection loop."""
from pathlib import Path
import sys
from unittest.mock import patch

BASE=[8]*4+[0]*12
SHIFT=BASE[:12]+[11]*4


def enable(w,p):
    if (w.model.opt.timestep!=.0005 or list(w.delay)!=BASE or
            list(p.delay)!=BASE or p.lag):
        raise ValueError('unexpected base schedule')
    w.delay[-4:]=[11]*4
    p.delay=SHIFT.copy()
    p.lag=True


def trial(root,site):
    from s2r_waitstation import scene
    from s2r_traction.hold_plant import Plant
    from s2r_contact.grade_transfer import split

    class Stress(scene.base.Friction):
        def prepare(self,*args,**kwargs):
            w,p=super().prepare(*args,**kwargs)
            if (p.intervals.__func__ is not Plant.intervals or
                    Plant.intervals.__globals__['split'] is not split):
                raise ValueError('unexpected schedule')
            self.plant=p
            self.world=w
            return w,p

        def record(self):
            if not (self.plant.lag and self.plant.delay==list(self.world.delay)==SHIFT):
                raise ValueError('delay changed')
            return dict(super().record(),extra_wheel_steps=11,step_s=.0005)

    if site not in scene.SITES:
        raise ValueError('unregistered site')
    # Preserve the original SR9 scene setup and checks. Add the perturbation just
    # after physical validation, before the first probe.step, and label metadata.
    from s2r_async import ground
    physical=ground.physical
    def stressed(w,p,surface,model):
        meta=physical(w,p,surface,model)
        if meta['delay_substeps']!=BASE or w.steps:
            raise ValueError('incorrect preflight')
        enable(w,p)
        return dict(meta,delay_substeps=w.delay.tolist(),extra_wheel_ms=5.5)
    with patch.object(scene.base,'Friction',Stress),patch.object(ground,'physical',stressed):
        scene.single(root,'ok',site)


if __name__=='__main__':
    trial(Path(sys.argv[1]).resolve(),sys.argv[2])
