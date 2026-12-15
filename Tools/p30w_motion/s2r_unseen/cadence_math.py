"""SE2-only counterfactual ONNX schedule on immutable 10 ms command ticks."""
import numpy as np

LEFT=.05501671139366314
RIGHT=-.025396849681415624
ARMS={'base':0.,'full':1.,'half':.5,'reverse':-1.}


def schedule(walk,cmd,gain):
    if (walk.ndim!=1 or not len(walk) or walk.dtype.kind!="b" or cmd.shape!=(len(walk),3)
            or not np.isfinite(cmd).all() or gain not in ARMS.values()):
        raise ValueError("valid SE2, walking and planned gain required")
    fire=np.zeros(len(walk),dtype=bool)
    fire[0]=True
    last=0
    accum=0.
    for i in range(1,len(walk)):
        x,y,z=cmd[i]
        if walk[i]!=walk[i-1]:
            last=i
            fire[i]=True
            accum=0.
            continue
        if walk[i] and x==y==0 and abs(z)>=.95:
            accum+=1-gain*(LEFT if z>0 else RIGHT)/2
        else:
            accum=i-last
        if accum>=1.5:
            last=i
            fire[i]=True
            accum-=2
    return fire
