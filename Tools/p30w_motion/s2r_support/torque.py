"""Conditional field diagnostics only. No hardware or physics output."""
import numpy as np
from s2r_response.drive_math import LEG, MS, RATIO, index, require

SHIFTS=tuple(range(-3,4))
LAGS=tuple(range(0,10*MS+1,MS//2))


def freshness(x):
    require(x.shape[1:]==(16,2) and len(x) and np.isfinite(x).all(),'q and dq')
    changes=np.r_[True,np.any(x[1:,LEG]!=x[:-1,LEG],axis=(1,2))]
    seq=np.arange(len(x))
    src=np.maximum.accumulate(np.where(changes,seq,0))
    previous=np.r_[-1,src[:-1]]
    return src,np.where(changes,seq-previous,1)


def choose(grid,causal):
    options=[k for k in grid if not causal or max(k[1:])<=0]
    require(options,'no hypotheses')
    def order(k):
        lag,q,v=k
        return abs(lag-5*MS),abs(q)+abs(v),k
    return [min(options,key=lambda k:(grid[k][i],*order(k))) for i in range(len(grid[options[0]]))]


def predict(u,x,z,q,v):
    require(min(z)+min(q,v)>=0 and max(z)+max(q,v)<len(x),'insufficient history')
    pos,vel,ff,kp,kd,limit=np.moveaxis(u[:,:,:6],-1,0)
    return RATIO*np.clip(ff+kp*(pos-x[z+q,:,0])+kd*(vel-x[z+v,:,1]),-limit,limit)


def surface(r, width=3):
    # Calculate the complete squared-error surface on equal-length subsets.
    shifts=tuple(range(-width,width+1))
    state,t,e=(r[k] for k in ('state','t','e'))
    selected=np.arange(len(t)-width)
    z=selected+len(state)-len(t)
    qvals=[state[z+i,:,0] for i in shifts]
    vvals=[state[z+i,:,1] for i in shifts]
    out={}
    memo={}
    for lag in LAGS:
        k=index(r['x'],t[selected],lag)
        pin=k.tobytes()
        if pin not in memo:
            u=r['u'][k]
            pos,vel,ff,kp,kd,limit=np.moveaxis(u[:,:,:6],-1,0)
            a=np.array([ff+kp*(pos-q) for q in qvals])
            b=np.array([kd*(vel-v) for v in vvals])
            no_clip=(np.max(abs(a),axis=0)+np.max(abs(b),axis=0)<=limit).all()
            if no_clip:
                a=a*RATIO-e[selected]
                b=b*RATIO
                values=(np.sum(a*a,axis=1)[:,None,:]+np.sum(b*b,axis=1)[None,:,:]
                       +2*np.einsum('aij,bij->abj',a,b))
            else:
                values=np.array([[np.sum((RATIO*np.clip(x+y,-limit,limit)-e[selected])**2,axis=0)
                                   for y in b] for x in a])
            memo[pin]=values
        for i,q in enumerate(shifts):
            for j,v in enumerate(shifts):
                out[lag,q,v]=memo[pin][i,j]
    return out

def decode_options(r,choices,trim):
    ids=np.arange(len(r['t'])-trim)
    z=ids+len(r['state'])-len(r['t'])
    out=np.empty((len(ids),16))
    age=np.empty_like(out)
    for lag,q,v in sorted(set(choices)):
        mask=[h==(lag,q,v) for h in choices]
        ix=index(r['x'],r['t'][ids],lag)
        out[:,mask]=predict(r['u'][ix],r['state'],z,q,v)[:,mask]
        age[:,mask]=((r['t'][ids]-r['x'][ix])/MS)[:,None]
    return out,age


def feature_set(r):
    # At most two historical differences and one historical MIT predecessor.
    st,t0=r['state'],r['t0']
    n=len(r['t'])
    h=len(st)-n
    z=np.arange(h-2,h+n)
    k=index(r['x'],t0[z],5*MS)
    require(k.min()>0,'MIT history')
    q,v=st[z,:,0],st[z,:,1]
    from s2r_response.drive_math import components
    u=r['u'][k]
    p,delta=components(u,q,v,st[z-1,:,1])
    w=components(r['u'][k-1],q,v,st[z-1,:,1])[0]-p
    source,age=freshness(st[:,:,:2])
    divisor=np.where(LEG,age[z,None],1)
    norm=delta/divisor
    position=-u[:,:,3]*(q-st[z-1,:,0])/divisor
    np.testing.assert_array_equal(r['p'],p[2:])
    np.testing.assert_array_equal(r['z'],delta[2:])
    np.testing.assert_array_equal(r['w'],w[2:])
    features=np.stack([p[2:],norm[2:],w[2:],norm[1:-1],norm[:-2],w[1:-1],w[:-2],position[2:]],axis=-1)
    active=source[h:]-h
    require(active[0]==0,'hold spans start')
    return features,active,age[h:]


def fit_history(dev):
    require([r['key'] for r in dev]==['CL2','CL3','CR1','CR2'],'C only')
    result={}
    for name,mask,width in [('leg',LEG,8),('wheel',~LEG,7)]:
        x=np.concatenate([r['features'][:,mask,:width].reshape(-1,width) for r in dev])
        y=np.concatenate([r['e'][:,mask].ravel() for r in dev])
        b,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
        require(rank==width,'rank')
        result[name]=b.tolist()+[0.]*(8-width)
    return result


def replay(r,prior,history):
    g,h,j=[np.where(LEG,prior['leg'][k],prior['wheel'][k]) for k in ('gp','hp','jp')]
    f=r['features']
    active=r['active']
    def hold(a):
        return np.where(LEG,a[active],a)
    old=g*r['p']+h*r['z']+j*r['w']
    norm=g*r['p']+h*f[:,:,1]+j*r['w']
    coeff=np.where(LEG[:,None],history['leg'],history['wheel'])
    extended=(f*coeff).sum(axis=2)
    return dict(prior=old,norm=norm,repeat=hold(norm),history=hold(extended))
