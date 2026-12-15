"""Post hoc small-speed dependence. No measured speed or future pedal command."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from .grip_run import verify,free,flatten,Monitor,hold,extract,records,output,require,sha

def length(speed,peak=8.):
    speed=np.asarray(speed)
    if not np.isfinite(speed).all() or not np.isfinite(peak) or peak<.01:raise ValueError('speed/peak')
    return .01+(peak-.01)/(1.+(speed/.10)**2)

def run(job):
    case,peak=job
    setup,step=Monitor.setup,Monitor.step
    def install(self,runner,*args):
        v=setup(self,runner,*args)
        self.ids_wheel=hold.sim.verify_model(runner.world.model,args[0]['names'])
        return v
    def vary(self,m,d):
        if self.ready:
            m.geom_friction[0,2]=1e-5
            m.geom_friction[self.ids_wheel,2]=length(d.qvel[self.ids],peak)*.001
        step(self,m,d)
    with patch.object(Monitor,'setup',install),patch.object(Monitor,'step',vary):
        rows=free(job)
    for table in rows:
        for r in table:
            r['mode']='taper'
    return rows

def main(dest):
    verify()
    receipt=json.loads((dest/'冻结.json').read_text())
    require(sha(dest/'选择.csv')==receipt['choice_sha'] and receipt['choice_mm']==8,'frozen selection')
    cases=[extract(*j) for j in records()[0]]
    with ProcessPoolExecutor(3) as pool:
        rows=flatten(list(pool.map(run,[(case,receipt['choice_mm']) for case in [None]+cases])))
    for label,table,n in zip(('检验','保持','自由','逐轴','初动'),rows,(32,8,12,192,48),strict=True):
        require(len(table)==n,'incomplete')
        output(dest,'衰减'+label,table)
if __name__=='__main__':main(Path(sys.argv[1]))
