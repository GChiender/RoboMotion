"""Continue only the already latched REVIEW recorder. Compare the full common prefix."""
import inspect,sys
from pathlib import Path
from unittest.mock import patch
from s2r_waitstation import scene
from s2r_crossdepth.common_extend import extend
from .outage_run import execute

def follow(root,tag,site):
    if tag not in ('burst','both'):raise ValueError('coverage')
    worker=scene.worker
    module=scene.loop
    src=extend(inspect.getsource(module.trial))
    env=dict(vars(module))
    exec(compile(src,'<C2 extended observation>','exec'),env)
    def record(job):
        # Same exposure ledger as s2r_camloop.run.clocks.
        class Log(scene.core.Sensors):
            def update(self,t,*args):
                value=super().update(t,*args)
                if t>=0:self.cam=list(self.bus.exposures)
                return value
        with patch.object(scene.core,'Sensors',Log):return env['trial'](job)
    def observe(args,*,case,mode):
        with patch.object(module,'trial',record):
            return worker(args,case=case,mode=mode)
    with patch.object(scene,'worker',observe):execute(root/'continued',tag,site)

if __name__=='__main__':follow(Path(sys.argv[1]).resolve(),*sys.argv[2:])
