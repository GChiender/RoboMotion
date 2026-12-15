"""Repeat the original policy and append the true recorded SE2 command stream."""
import sys,json
from pathlib import Path
import numpy as np
from s2r_jointloop.phase_validate import independent,record
from .ground_raw import source,baseline,D,FILES,labels,MS,require,sha,PINS

def run(out,keys=None):
    f=D/'原厂策略闭环/跨速接触01/跨速积分/design.json'
    require(sha(f)==PINS[f],'lag')
    lag=json.loads(f.read_text())['lag']
    out.mkdir(exist_ok=keys is not None)
    for series in [*FILES,'D']:
        raw=source(series)
        for key in (('D1','D2') if series=='D' else (series,)):
            if keys and key not in keys:continue
            require(not (out/(key+".npz")).exists(),"existing")
            z=baseline(key,raw)
            t=z['board'];anchor=max(labels(raw,key).values())
            stop=anchor+(2950 if key=='D1' else 5800)*MS
            wall=np.arange(t[0],stop,20*MS)
            np.testing.assert_array_equal(t,wall[:len(t)])
            cmd=dict(cmd_board_ns=raw['cmd_t'],cmd=raw['cmd'])
            model=independent(cmd,wall,lag,z['params'])
            states=[]
            for tm in wall:
                states.append(record(model))
                model.step(None)
            states=np.array(states);mit=np.array(model.targets)
            np.testing.assert_array_equal(z['sim'],states[:len(t)])
            np.testing.assert_array_equal(z['sim_mit'],mit[:len(z['sim_mit'])])
            require(np.isfinite(states).all() and not any(x.number for x in model.world.data.warning),'solver')
            print(key,len(t),len(wall),len(z['sim_mit']),len(mit),flush=True)
            np.savez_compressed(out/(key+'.npz'),board=wall,states=states,mit=mit,order=z['axis_names'],ref=len(t))
if __name__=='__main__':run(Path(sys.argv[1]))
