"""Preserve the actual callback failure. Do not synthesize provider success or continue a failed graph."""
from concurrent.futures import ProcessPoolExecutor
import sys,traceback
from pathlib import Path
import numpy as np
from . import ground as g,ground_stress as stress


def is_startup_error(exc,t,n):return type(exc) is KeyError and exc.args==('model',) and t==0 and n==160


def observed(job):
    dest,layout,site,surface,model,rule=job
    try:
        return g.one(job)
    except KeyError as exc:
        stack={fr.f_code.co_name:fr.f_locals for fr,_ in traceback.walk_tb(exc.__traceback__)}
        if not is_startup_error(exc,stack['tick']['t'],len(stack['trial']['warm'])):raise
        a,b,c=stack['one'],stack['trial'],stack['tick']
        m=b['m'];p=b['probe'];z=c['z']
        f=dest/surface/rule/(site+'_'+model+'_hybrid_normal')
        data=np.concatenate(a['blocks'])[:a['i']]
        g.require(len(data)==6400 and np.array_equal(data[39::40],b['warm']) and not b['controls'],'warm up')
        with (f/'启动.npz').open('xb') as stream:
            np.savez_compressed(stream,full=data,gyro=a['sensors'],gate=a['gates'],friction=p.mu,wheel_x=p.x)
        rec=dict(site=site,surface=surface,dynamics=model,rule=rule,clock_ms=0,meta=a['ctx']['meta'],
             status=z['status'],reason=z.get('reason'),proposal=('model' in z),error='KeyError(model)',
             stopped=bool(m.stop),fault=m.fault,speed_peak=float(m.peak),spin_peak=float(m.spin),
             effects=z['effects'],observations=g.sha(f/'启动.npz'))
        g.sim.write(f/'启动.json',rec)
        print('STARTUP',rec,flush=True)
        return rec


def run(dest,pressure):
    layouts=g.verify(dest)
    out=dest if pressure else dest/'启动复核'
    if not pressure:out.mkdir()
    jobs=[]
    for site,surface,model,rule in g.matrix(layouts):
        if not pressure and (surface!='DW' or model!='sr9'):continue
        (out/surface/rule).mkdir(parents=True,exist_ok=True)
        jobs.append((out,layouts[site],site,surface,model,rule))
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(observed,jobs))
    g.sim.write(out/'诊断.json',rows)


if __name__=='__main__':
    g.d.offline()
    dest=Path(sys.argv[1])
    run(dest,False)
    with stress.experiment():run(dest/'横穿压力',True)
