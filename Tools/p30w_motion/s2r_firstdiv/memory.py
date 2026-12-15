"""Warm up on a guarded prefix, then diagnose contiguous policy errors."""
from .shared import *
from .observe import active

def history(x):
    ticks=x.st[0]-np.arange(5,0,-1)*20*MS
    ix=x.k[0]-np.arange(5,0,-1)*10
    at=ticks-1450000
    require(np.all(x.tx[ix]>at) and np.all(x.tx[ix-1]<at) and np.all(x.tx[ix]<x.begin),'history clock')
    require(np.all(x.u[ix,12:,4]==5),'standing prefix')
    seen,j,i=observed(x,0,0,at)
    d=prior.Driver('zero').stand
    req=ref.rec.sim.prior.past._shaped(x.r,x.begin)[0]
    for k,o in enumerate(ix):
        w,g,q,dq=[v[k] for v in seen]
        d.step(w,g,q[:12],dq[:12],req[k],previous=d.previous_action(x.u[o-1,:12]))
    require(d._history.shape==(5,45),'history size')
    return d._history.copy(),dict(ticks=ticks.tolist(),guard_ns=1450000,imu=x.it[i].tolist(),state=x.jt[j].tolist(),
                  prev=x.tx[ix-1].tolist(),last_imu=int(x.it[i[-1]]),last_joint=int(x.jt[j[-1]]),hash=digest(d._history))

def warm(x):
    history0,info=history(x)
    x.initial=dict(x.initial,hist=history0)
    at=clock(x,1450,'nominal')
    obs,j,i=observed(x,0,0,at)
    return obs,j,i,info

def missed(delta):
    require(delta.ndim==2 and delta.shape[1]==16 and np.isfinite(delta).all(),'score shape')
    return np.flatnonzero((abs(delta[:,:12]).max(1)>1.e-6)|(abs(delta[:,12:]).max(1)>1.e-5))

def counter(x,obs,n,ix,tag,shift):
    t=x.it if tag=='imu' else x.jt
    k=ix[n]+shift
    actual=x.pub[x.fire][n]
    if t[k]>=actual:return None
    require(k>=0 and abs(actual-t[k])<16*MS,'age')
    obs=[a.copy() for a in obs]
    if tag=='imu':
        v=x.imu[k];a,b,c,d=v[6:10]/np.linalg.norm(v[6:10])
        obs[0][n]=v[3:6];obs[1][n]=-np.array([2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)])
    else:
        obs[2][n],obs[3][n]=x.j[k].T
    return obs

def run(dest):
    dest.mkdir()
    x=prepare()
    obs,j,i,info=warm(x)
    summary=[];drops=[];test=[];records=[]
    for mask in range(1,32):
        y=modified(x,mask,obs)
        summary.extend(scores(x,y,mask=mask))
        if mask not in (15,31):continue
        err=prior.active(y[x.fire]-x.real[x.fire])
        keep=missed(err)
        for n in keep:
            k=np.flatnonzero(x.fire)[n]
            drops.append(dict(mask=mask,n=n,board_ns=x.pub[k],mode=int(x.mode[k]),k=k,
                joint_ns=x.jt[j[n]],imu_ns=x.it[i[n]],hip=rms(err[n,:4]),legs=rms(err[n,4:12]),wheel=rms(err[n,12:])))
        for n,k in enumerate(np.flatnonzero(x.fire)):
            records.append(dict(mask=mask,n=n,k=k,board=x.pub[k],sim=x.st[k],mode=int(x.mode[k]),hit=int(n not in keep),
              hip=rms(err[n,:4]),legs=rms(err[n,4:12]),wheel=rms(err[n,12:]),ff=rms((y[k]-x.real[k])[12:,2])))
    for n in keep[np.diff(keep,prepend=-100)>1]:
        for tag,ix,t in [('imu',i,x.it),('joint',j,x.jt)]:
            for shift in [-1,1]:
                alt=counter(x,obs,n,ix,tag,shift)
                if alt is None:continue
                y=modified(x,31,alt)
                err0=prior.active(y[x.fire]-x.real[x.fire])
                require(np.array_equal(err0[:n],err[:n]) and np.array_equal(err0[n+5:],err[n+5:]),'outside history')
                span=err0[n:n+5]
                test.append(dict(n=n,stream=tag,shift=shift,selected=t[ix[n]+shift],nominal=t[ix[n]],
                   guard=x.st[x.fire][n]-1450000,pub=x.pub[x.fire][n],hits=5-len(missed(span)),peak_leg=abs(span[:,:12]).max(),
                   peak_wheel=abs(span[:,12:]).max()))
    dump(dest/'预热.csv',summary);dump(dest/'残差.csv',drops);dump(dest/'反事实.csv',test);dump(dest/'逐拍.csv',records)
    put(dest/'来源.json',dict(**info,plan=sha(HERE/'记忆.md'),code=sha(Path(__file__))))
    for r in summary:
        if r['mask'] in (15,31):print(r['mask'],r['clip'],r['hits'],r['n'],r['hip'],r['wheel'])
if __name__=='__main__':run(Path(sys.argv[1]))
