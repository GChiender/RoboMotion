"""Re-decode the closest plateau. Select the first two seconds before inspecting x."""
from choose import HERE, MS, TARGET, src, evaluate
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import sys

def verify():
    saved = src.load(HERE/'result.json')
    best = saved['candidates'][0]
    name, start = best['name'],best['start']
    stop = start + 2000 * MS
    src.require(best['stop']>=stop and saved['target']==TARGET,'coverage')
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=src.read(name,src.sources()[name],pool)
    src.require(evaluate(data,start,best['stop'])==saved['windows']['whole'],'source changed')
    result=evaluate(data,start,stop)
    src.require(result["ymin"] == result["ymax"] == best["y"],'unexpected direction')
    ix=(data['se2'][:,0]>=start)&(data['se2'][:,0]<stop)
    x=data['velocity'][ix,0]
    result.update(forward=int(np.sum(x>0)),reverse=int(np.sum(x<0)))
    return dict(source=str(src.SESSION), action=name, target_y=TARGET, selected_y=best['y'],
                window=result, earlier_2s=evaluate(data,start-2000*MS,start),
                later_2s=evaluate(data,stop,stop+2000*MS))
if __name__=='__main__':
    out=verify()
    dest=HERE/'two_seconds.json'
    if sys.argv[1:]==['--write']:
        with dest.open("x") as f:
            json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False)
    else:
        src.require(out==src.load(dest),'two-second audit changed')
    for key in ['earlier_2s','window','later_2s']:
        print(key,{k:v for k,v in out[key].items() if k in ('n','forward','reverse','x_nonzero','yaw_nonzero','ymin','ymax','mit','mit_transitions','se2_breaks','mit_breaks','mit_heart_breaks')})
