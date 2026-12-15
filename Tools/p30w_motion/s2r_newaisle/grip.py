import numpy as np
FIT=('左横移_003','左横移_005')
WHEELS=('FL','FR','RL','RR')
ARMS=(.25,.5,1.,2.,4.,8.)

def select(rows):
    errors={(r['clip'],r['axis'],r['arm']):r['rmse'] for r in rows}
    if len(errors)!=len(rows) or set(errors)!={(c,w,a) for c in FIT for w in WHEELS for a in ARMS}:
        raise ValueError('wrong search coverage')
    if any(not np.isfinite(v) or v<0 for v in errors.values()):
        raise ValueError('invalid RMSE')
    return min(ARMS,key=lambda a:(sum(errors[c,w,a]**2 for c in FIT for w in WHEELS),a))

def hit(pair):
    return len(pair)==3 and (all(x>.05 for x in pair) or all(x<-.05 for x in pair))

def configure(m,ids,arm):
    g=np.r_[0,ids]
    if (len(set(g))!=5 or len(ids)!=4 or np.min(g)<0 or np.max(g)>=len(m.geom_friction)
            or arm not in (0.,.01,*ARMS) or m.npair or m.opt.cone!=1 or m.opt.impratio!=100.
            or m.geom_priority[g].any() or not np.array_equal(m.geom_condim[g],[3,1,1,1,1])
            or not np.array_equal(m.geom_friction[g,0],[.5,.7,.7,.7,.7])):
        raise ValueError('unexpected model or trial')
    if arm:
        m.geom_condim[0]=6
        m.geom_friction[g,1]=1.e-5
        m.geom_friction[g,2]=arm/1000.

def check_bounds(normal,rolling,arm):
    if (not np.isfinite(normal+rolling+arm) or min(normal,rolling,arm)<0
            or rolling>normal*arm/1000.+1.e-8):
        raise ValueError(('rolling moment outside cone',normal,rolling,arm))
