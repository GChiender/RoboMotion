"""Diagnostic comparison of the failed attempts. No reward or deployment connection."""
from wheel_margin import *
from native_return import Native
from bilateral import diagnose
from bounds_trace import intervention
from concurrent.futures import ProcessPoolExecutor
from measure import tl

def trace(job):
    cls,k,folder=job
    details={}
    class Observe(cls):
        def _slow(self,u,wz,vx,request,f,err,handover,legs,wheels):
            try:return super()._slow(u,wz,vx,request,f,err,handover,legs,wheels)
            except ValueError:
                details.update(turns=getattr(self,'trims',0),proportion=3*err,integral=self.integral)
                raise
    Observe.__name__=cls.__name__
    r=diagnose((Observe,k,folder))
    return {**r,'turns':'','proportion':'','integral':'',**details}

def run(folder,classes):
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(8) as pool:
        out=list(pool.map(trace,[(cls,k,folder)for cls in classes for k in intervention()]))
    tl.table(folder/'results.csv',out)
    for r in out:print(*[r[k]for k in ('controller','g','end_ms','tilt_deg','first_pre_ms','first_clip_ms','turns','proportion','integral','exception')])

if __name__=='__main__':run(ROOT/sys.argv[1],(Native,Reserved))
