"""Continue only the recording after REVIEW. Preserve all vetoes and the 8 s cap."""
from pathlib import Path
from functools import partial
import inspect,sys
from unittest.mock import patch
from .common_run import worker

ARMS=('all_guard','total_guard','front_guard','short_guard','expired_guard','expired_old')

def extend(text):
    line='if t-finished>=600 and cam.settle.stop:break'
    if text.count(line)!=1 or text.count('if t-finished>=8000')!=1:
        raise ValueError('unknown review terminator')
    return text.replace(line,line.replace('>=600','>=7600'))

def record(args,*,mode,job):
    from s2r_waitstation import loop
    source=extend(inspect.getsource(loop.trial))
    env=dict(vars(loop))
    exec(compile(source,'<K632 extended review>', 'exec'),env)
    with patch.object(loop,'trial',env['trial']):
        return worker(args,mode=mode,job=job)

def run(dest,job):
    from s2r_waitstation import scene
    if job not in ARMS:raise ValueError('unknown arm')
    spec,mode=scene.plan('ok','K632')
    if spec['device'] is not False:raise ValueError('offline')
    folder=dest/'continued'/job/'ok/K632'
    folder.mkdir(parents=True)
    scene.run.invoke(folder/scene.G,1,spec,partial(record,mode=mode,job=job))
    print('continued',job,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
