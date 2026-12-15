"""LangGraph/ONNX/MuJoCo offline only. One simulator and clock per job."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import sys,time,json
from .checkpoint import HERE,OLD,PIN,load,require,put,sha
from . import pair
from s2r_mapshift import dispatch,world,freeze
def panel():
    rows=[]
    for i,(site,entry) in enumerate(load().items()):
        sign=1 if i%2==0 else -1
        for arm,mode,bias in [('light','jitter',sign*.6),('plus','drift',2.),('minus','drift',-2.),('lost','blind',sign*2.)]:
            rows.append((site,arm,mode,bias,entry))
    return rows
def stamp():
    freeze.check()
    return dict(source=PIN,plan=sha(HERE/'偏航.md'),previous=sha(OLD/'冻结.json'),
       code={p.name:sha(p) for p in [Path(__file__),Path(pair.__file__)]},items=[list(r[:4]) for r in panel()])
def task(dest,row):
    site,arm,mode,bias,entry=row
    folder=dest/arm/(site+'_'+mode)
    with patch.object(world,'pulse',lambda mode,age:pair.pulse(mode,age,bias)):
        return dispatch.run(folder,site,mode,entry)
def run(dest,selected,n,again=False):
    freeze.check()
    if not again:dest.mkdir()
    f=dest/'计划.json'
    if not again:put(f,stamp())
    require(stamp()==json.loads(f.read_text()),'version')
    for arm in {r[1] for r in selected}:(dest/arm).mkdir(exist_ok=again)
    with ProcessPoolExecutor(n) as pool:
        start=time.monotonic()
        todo={pool.submit(task,dest,r):r for r in selected if not (dest/r[1]/(r[0]+'_'+r[2])/'log.json').exists()}
        errors=[]
        for i,f in enumerate(as_completed(todo),1):
            try:print(i,round(time.monotonic()-start,1),todo[f][1],*f.result(),flush=True)
            except Exception:
                __import__('traceback').print_exc()
                errors.append(todo[f][:4])
        require(not errors,str(errors))
if __name__=='__main__':run(HERE/'航向',panel(),int(sys.argv[1]),len(sys.argv)>2)
