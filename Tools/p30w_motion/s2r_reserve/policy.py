"""Wheel target attenuation on a simulated veto. No transport or physical endpoint."""
import numpy as np

ACTIONS=(0.,.25,.5,.75,1.)

def brake(target,velocity,cmd,veto,strength):
    if (type(strength) not in (float,int) or strength not in ACTIONS or type(veto)!=bool
        or np.shape(target)!=(16,6) or np.shape(velocity)!=(4,) or np.shape(cmd)!=(3,)
        or not all(np.isfinite(v).all() for v in (target,velocity,cmd))):
        raise ValueError('invalid simulated action')
    if not veto or strength==0 or max(abs(x) for x in cmd)<=1.e-10:
        return target
    out=target.copy()
    z=out[-4:,1]
    z-=strength*np.sign(z)*np.clip(np.sign(z)*velocity,0,np.abs(z))
    return out

def state(v,last):
    return (float(np.mean(np.abs(v))),float(abs(last[2])))

def decide(rule,x):
    return rule['left'] if rule['field']<0 or x[rule['field']]<=rule['cut'] else rule['right']

def fit(obs,loss):
    x,y=np.asarray(obs,float),np.asarray(loss,float)
    n=len(x)
    if n<4 or x.shape!=(n,2) or y.shape!=(n,len(ACTIONS)) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('invalid training grid')
    def best(i):return int(np.argmin(y[i].sum(0)))
    a=best(np.arange(n))
    options=[(float(y[:,a].mean()),-1,0.,a,a)]
    for field in range(2):
        z=np.unique(x[:,field])
        for cut in (z[1:]+z[:-1])*.5:
            left=x[:,field]<=cut
            if 4<=left.sum()<=n-4:
                a,b=best(left),best(~left)
                value=float(np.mean(np.where(left,y[:,a],y[:,b])))
                options.append((value,field,float(cut),a,b))
    score,f,c,a,b=min(options)
    return dict(cost=score,field=f,cut=c,left=ACTIONS[a],right=ACTIONS[b])
