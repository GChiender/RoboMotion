"""Independent streaming calculation of the extended field estimate. No effort input."""
from collections import deque
import numpy as np
from s2r_transfer.sessions import require


def stream(t,xv,x,u,beta):
    require(xv.shape==(len(t),16,2) and u.shape==(len(x),16,6),'signal identity')
    legs=np.array([j%4<3 for j in range(16)])
    coef=np.array([beta['leg' if leg else 'wheel'] for leg in legs])
    output=np.zeros((len(t)-64,16))
    last=0
    queue=deque(maxlen=3)
    j=-1
    for i in range(1,len(t)):
        same=np.array_equal(xv[i,legs],xv[i-1,legs])
        count=i-last if not same else 1
        if not same:
            last=i
        if i<62:
            continue
        while j+1<len(x) and x[j+1]<=t[i]-5_000_000:
            j+=1
        require(j>0,'unobserved MIT history')
        q,v=xv[i].T
        def pd(pkt):
            target,speed,ff,kp,kd,limit=pkt.T
            return np.clip(kp*(target-q)+kd*(speed-v)+ff,-limit,limit)
        p=pd(u[j])
        w=pd(u[j-1])-p
        z=-u[j,:,4]*(v-xv[i-1,:,1])
        z[legs]/=count
        pos=-u[j,:,3]*(q-xv[i-1,:,0])
        pos[legs]/=count
        queue.appendleft((z,w))
        if i<64:
            continue
        y=output[i-64]
        for col,value in enumerate([p,z,w,queue[1][0],queue[2][0],queue[1][1],queue[2][1],pos]):
            y+=coef[:,col]*value
        if same:
            require(i>64,'uninitialized')
            y[legs]=output[i-65,legs]
    return output


def blocks(r,model):
    from .torque import replay
    y=stream(r['t0'],r['state'][:,:,:2],r['x'],r['u'][:,:,:6],model['history'])
    ref=replay(r,model['prior'],model['history'])
    np.testing.assert_allclose(y,ref['history'],atol=1e-11,rtol=0)
    times=r['t']
    window=(times-int(r['summary']['start_ns']))//1_000_000_000
    rows=[]
    leg=np.arange(16)%4!=3
    for i in np.unique(window):
        ix=window==i
        for group,mask in [('leg',leg),('wheel',~leg)]:
            def rms(a):
                return np.sqrt(np.mean((a[ix][:,mask]-r['e'][ix][:,mask])**2))
            rows.append(dict(series=r['key'],group=group,second=i,start_ns=times[ix][0],last_ns=times[ix][-1],
                n=int(ix.sum()),max_difference=np.max(abs(y[ix][:,mask]-ref['history'][ix][:,mask])),
                norm=rms(ref['norm']),repeat=rms(ref['repeat']),history=rms(y)))
    return rows


def equal_targets(r):
    t,x,u=r['t'],r['x'],r['u']
    a=x.searchsorted(t-4_500_000,'right')-1
    b=x.searchsorted(t-5_000_000,'right')-1
    keep=np.flatnonzero(a!=b)
    require(len(keep)==1 and np.array_equal(u[a,:,:6],u[b,:,:6]),'D control equivalence')
    return [dict(series=r['key'],stamp_ns=t[i],i=i,x45_ns=x[a[i]],x50_ns=x[b[i]],
                 heart45=u[a[i],0,6],heart50=u[b[i],0,6],
                 max_control_error=np.max(abs(u[a[i],:,:6]-u[b[i],:,:6]))) for i in keep]
