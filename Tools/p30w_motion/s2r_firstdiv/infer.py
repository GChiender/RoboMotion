"""Teacher-intervention replay. Sensor substitutions are diagnostic only."""
from s2r_floorframe import policy as prev
from s2r_contact.policy_forecast import Feed
from .observe import before,marks,maskbits,MS
from .source import OLD,HERE,PIN,require,sha,dump,put,read,Path
from types import SimpleNamespace
from unittest.mock import patch
import json,sys,numpy as np
from copy import deepcopy
ref,prior,digest=prev.ref,prev.prior,prev.digest

def prepare():
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'reference revision')
    r,parts=prev.lateral()
    sg=prev.segments(r,parts)[1:]
    baseline=json.loads((OLD/'指令/方案.json').read_text())
    start=baseline['first_ns']
    sensor=ref.rec.sim.prior.initial.prefix(r,start)
    template=ref.rec.sim.archive('CL2')[2]
    t=np.arange(start,sg[-1]['off']+400*MS,20*MS,dtype='i8')
    a=dict(t=t,names=template['names'],params=template['params'],cmd=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t']))
    stored=[];initial={}
    act=Feed.action
    def tap(self,walk,w,g,q,v,c,past=None):
        require(past is None,'free observation')
        if not stored:
            m=self.driver
            require(tuple(m.walk.names)==ref.AXES==tuple(a['names']) and not m.mode and not walk,'policy axes')
            initial.update(hist=m.stand._history.copy(),last=m.stand._previous.copy(),
                    anchor=self.stand.anchor.copy(),hold=self.hold)
        stored.append((w.copy(),g.copy(),q.copy(),v.copy(),c.copy()))
        return act(self,walk,w,g,q,v,c,past)
    with patch.object(Feed,'action',tap):
        z,state,last=ref.plant.predict('B02',sensor,a,set())
    require(last==baseline['last_initial_ns']<start and digest(z['history'],z['mit'])==baseline['trace'],'free rollout')
    perm=ref.rec.order(r['joint_names'],a['names'])
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    st=z['tick']
    mode,fire=prev.cycle(z['shaped'])
    require(np.array_equal(mode,z['walk']) and len(stored)==fire.sum(),'fire')
    k=marks(tx,u,st,fire);pub=tx[k]
    require(np.array_equal(mode,u[k,12,4]==3),'mode')
    cutoff=np.minimum(st,pub)[fire]
    past=k[fire]-1
    require(np.all(tx[past]<cutoff),'previous MIT')
    free=tuple(np.stack(x) for x in zip(*stored))
    np.testing.assert_array_equal(free[4],z['shaped'][fire])
    x=SimpleNamespace(r=r,sg=sg,st=st,z=z,world=state['world'],initial=initial,free=free,perm=perm,
        tx=tx,u=u,pub=pub,k=k,cutoff=cutoff,fire=fire,mode=mode,real=u[k],past=u[past],past_ns=tx[past],
        jt=r['send_ns'],j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2),
        it=r['raw_imu_send_ns'],imu=r['raw_imu'],begin=start)
    for s in sg:require(s['start'] in pub[fire] and s['stop'] in pub[fire],'matched switch')
    return x

def observed(x,lag=0,skip=1,policy_time=None):
    at=x.cutoff if policy_time is None else policy_time
    j=before(x.jt,at,lag,4*MS)
    i=before(x.it,at,0,10*MS,skip)
    require(np.max(at-x.it[i])<=16*MS,'stale IMU')
    q=x.imu[i,6:10]
    norm=np.linalg.norm(q,axis=1)[:,None]
    require(np.max(abs(norm-1))<.02,'attitude')
    a,b,c,d=(q/norm).T
    down=-np.stack([2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)],axis=1)
    return (x.imu[i,3:6],down,x.j[j,:,0],x.j[j,:,1]),j,i

def modified(x,mask,obs,shaped=None):
    w,q,v,h,past=maskbits(mask)
    m=x.initial
    feed=Feed(prior.Driver('zero'),m['hold'],m['anchor'].copy())
    d=feed.driver;d.mode=False
    d.stand._history=m['hist'].copy();d.stand._previous=m['last'].copy()
    def axes(k,b):
        return np.c_[(obs if b else x.free)[k][:,:12],(obs if h else x.free)[k][:,12:]]
    omega,down=(obs if w else x.free)[:2]
    pos,vel=axes(2,q),axes(3,v)
    cmd=x.free[4] if shaped is None else shaped
    out=np.empty_like(x.real)
    j=0
    for i,on in enumerate(x.mode):
        if x.fire[i]:
            out[i]=feed.action(on,omega[j],down[j],pos[j],vel[j],cmd[j],x.past[j] if past else None)
            j+=1
        else:out[i]=out[i-1]
    if mask==0 and shaped is None:np.testing.assert_array_equal(out,x.z['mit'])
    require(j==len(omega) and np.isfinite(out).all(),'invalid predictions')
    return out

def groups(x):
    yield 'all',x.fire
    yield 'stand',x.fire&~x.mode
    yield 'walk',x.fire&x.mode
    for s in x.sg:
        i=x.pub.searchsorted(s['start'])
        yield s['clip'],x.fire & (np.arange(len(x.st))>=i) & (np.arange(len(x.st))<i+48)
def rms(d):return float(np.mean(d*d)**.5)
def scores(x,y,**key):
    err=y-x.real
    hits=np.max(abs(err[:,:12,0]),axis=1)<=1e-6
    wheel=np.max(abs(err[:,12:,1]),axis=1)<=1e-5
    for k,a in groups(x):
        first=np.flatnonzero(a)[0];d=err[a];e=err[first]
        yield dict(**key,clip=k,n=int(a.sum()),hits=int((hits&wheel&a).sum()),hip=rms(d[:,:4,0]),legs=rms(d[:,4:12,0]),
            wheel=rms(d[:,12:,1]),first_hip=rms(e[:4,0]),first_wheel=rms(e[12:,1]),ff=rms(d[:,12:,2]),
            max_gain=abs(d[:,:,3:]).max(),hash=digest(y[a]))
def run(dest):
    dest.mkdir()
    x=prepare()
    obs,j,i=observed(x)
    rows=[];temps=[];frames=[];per=[];detail=[]
    for mask in range(32):
        y=modified(x,mask,obs)
        rows.extend(scores(x,y,mask=mask))
        if mask not in (0,1,2,4,8,15,16,31):continue
        for n,k in enumerate(np.flatnonzero(x.fire)):
            d=prior.active(y[k:k+1]-x.real[k:k+1])[0]
            is_new=k and x.mode[k]!=x.mode[k-1]
            frames.append(dict(mask=mask,update=n,tick=k,board=x.pub[k],sim=x.st[k],mode=int(x.mode[k]),edge=int(bool(is_new)),
                cutoff=x.cutoff[n],state=x.jt[j[n]],imu=x.it[i[n]],prior=x.past_ns[n],hip=rms(d[:4]),leg8=rms(d[4:12]),
                wheel=rms(d[12:]),match=int(abs(d[:12]).max()<=1e-6 and abs(d[12:]).max()<=1e-5)))
        for clip,sel in groups(x):
            delta=prior.active(y[sel]-x.real[sel])
            for axis,name in enumerate(ref.AXES):
                per.append(dict(mask=mask,clip=clip,axis=name,n=len(delta),rmse=rms(delta[:,axis]),bias=delta[:,axis].mean(),
                                peak=abs(delta[:,axis]).max(),first=delta[0,axis]))
    for lag in range(0,3001,500):
        for skip in [0,1]:
            vals,_,_=observed(x,lag*1000,skip)
            y=modified(x,31,vals)
            temps.extend(scores(x,y,lag_us=lag,skip=skip))
    for k,sel in groups(x):
        ids=sel[x.fire]
        for tag,f,g in zip(['omega','down','q','dq'],x.free[:4],obs):
            used=[('body',slice(None))] if tag in ['omega','down'] else [('hip',slice(0,4)),('leg8',slice(4,12)),('wheel',slice(12,None))]
            for part,sl in used:
                d=(f-g)[ids,sl]
                detail.append(dict(clip=k,n=len(d),kind=tag,part=part,rms=rms(d),first=rms(d[0]),peak=abs(d).max()))
    dump(dest/'按组.csv',rows);dump(dest/'逐拍.csv',frames);dump(dest/'逐轴.csv',per)
    dump(dest/'时序.csv',temps);dump(dest/'观测.csv',detail)
    put(dest/'来源.json',dict(models=prior.HASHES,code=sha(Path(__file__)),sample=sha(Path(__file__).with_name('observe.py')),
       parent=PIN,plan=sha(HERE/'plan.md'),first=x.begin,updates=int(x.fire.sum()),duration_ms=len(x.st)*10,
       trace=digest(x.z['history'],x.z['mit']),raw=digest(x.real),tick=digest(x.st,x.pub),coverage=len(x.k),
       min_age=int(min((x.cutoff-t).min() for t in [x.it[i],x.jt[j],x.past_ns]))))
    for r in rows:
        if r['mask'] in (0,15,31):print(r['mask'],r['clip'],r['n'],r['hits'],*(round(r[z],6) for z in ['hip','legs','wheel','first_hip','first_wheel','ff']))
if __name__=='__main__':run(Path(sys.argv[1]))
