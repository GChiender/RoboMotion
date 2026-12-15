"""Check the frozen rule across earlier lateral pulses. Development data only."""
from .memory import *
from . import time_grid as tm
def run(dest):
    dest.mkdir()
    probes=[];detail=[];files={}
    cross=read(HERE.parent/'phase/正式/整组.csv')
    for group,r,spans,first,idx in tm.get_cases(files):
        idx=tm.opening(r,group,spans,first,idx,{'起点':[]})
        clocks,k=tm.align(r,spans,first,idx)
        st=clocks['fixed']
        cmd,w,f,hits=tm.shaping(r,st,1450)
        tx=r['raw_target_send_ns'];m=r['raw_target'];pub=tx[k]
        match,=[d for d in cross if d['group']==group]
        require(digest(k,pub,m[k])==match['observed_events'] and
            digest(st,hits,cmd)==match['selected'],'reference checksum')
        order=ref.rec.order(r['joint_names'],ref.AXES)
        u=m[:,order,:6]
        x=SimpleNamespace(jt=r['send_ns'],j=np.stack([r['q'][:,order],r['dq'][:,order]],axis=2),
                          it=r['raw_imu_send_ns'],imu=r['raw_imu'])
        starts=np.flatnonzero(w&~np.r_[True,w[:-1]])
        ends=np.flatnonzero(~w&np.r_[False,w[:-1]])
        for (name,on,off),a,b in zip(spans,starts,ends,strict=True):
            sel=np.arange(a,b,2)
            require(np.array_equal(sel,np.flatnonzero(f[a:b])+a) and on<=pub[a]<pub[b] and pub[a]<off,'interval')
            ids=k[sel]
            require(np.all(u[ids,12:,4]==3) and np.all(u[ids-1][1:,12:,4]==3),'mode')
            for rule in ['guard','packet']:
                at=st[sel]-1450000 if rule=='guard' else np.minimum(st[sel],pub[sel])
                require(np.all(tx[ids-1]<at) and np.all(at<=tx[ids]),'availability')
                (omega,down,q,v),j,i=observed(x,0,int(rule=='packet'),at)
                for past in [False,True]:
                    feed=Feed(prior.Driver('zero'),False)
                    feed.driver.mode=False
                    y=np.stack([feed.action(True,omega[n],down[n],q[n],v[n],cmd[s],u[ids[n]-1] if past else None)
                                  for n,s in enumerate(sel)])
                    y0=u[ids]
                    err=prior.active(y-y0)
                    key=dict(group=group,clip=name,method='teacher' if past else 'sensors',rule=rule)
                    for n,r0 in enumerate(err):
                        detail.append(dict(**key,n=n,mit=tx[ids[n]],cut=at[n],joint=x.jt[j[n]],imu=x.it[i[n]],
                                 hit=int(len(missed(r0[None,:]))==0),hip=rms(r0[:4]),leg8=rms(r0[4:12]),wheel=rms(r0[12:])))
                    probes.append(dict(**key,n=len(sel),hits=len(sel)-len(missed(err)),first24=min(len(sel),24)-len(missed(err[:24])),
                          hip=rms(err[:,:4]),leg8=rms(err[:,4:12]),wheel=rms(err[:,12:]),first=rms(err[0,:4]),
                          prefired=int(sel[0]),max_gain=abs(y[:,:,3:]-y0[:,:,3:]).max(),pred=digest(y),truth=digest(y0)))
                    if rule=='guard':print(name,past,probes[-1]['hits'],len(sel),probes[-1]['hip'],probes[-1]['wheel'],flush=True)
    dump(dest/'行走.csv',probes);dump(dest/'逐拍.csv',detail)
    put(dest/'来源.json',dict(inputs=files,plan=sha(HERE/'跨段.md'),code=sha(Path(__file__)),clock=sha(Path(tm.__file__))))
if __name__=='__main__':run(Path(sys.argv[1]))
