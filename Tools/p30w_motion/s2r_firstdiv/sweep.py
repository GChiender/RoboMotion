"""Sweep guarded read times for the nine known walk intervals. Keep SE2 scheduling frozen."""
from .transfer import *
def run(dest):
    dest.mkdir()
    paths={}
    summary=[];limits=[];ticks=[]
    for group,r,spans,first,idx in tm.get_cases(paths):
        idx=tm.opening(r,group,spans,first,idx,{'起点':[]})
        clocks,k=tm.align(r,spans,first,idx)
        st=clocks['fixed']
        cmd,w,f,_=tm.shaping(r,st,1450)
        tx=r['raw_target_send_ns'];m=r['raw_target'];pub=tx[k]
        order=ref.rec.order(r['joint_names'],ref.AXES)
        u=m[:,order,:6]
        x=SimpleNamespace(jt=r['send_ns'],j=np.stack([r['q'][:,order],r['dq'][:,order]],axis=2),
                          it=r['raw_imu_send_ns'],imu=r['raw_imu'])
        starts=np.flatnonzero(w&~np.r_[True,w[:-1]])
        ends=np.flatnonzero(~w&np.r_[False,w[:-1]])
        for (name,on,off),a,b in zip(spans,starts,ends,strict=True):
            sel=np.arange(a,b,2)
            ids=k[sel]
            require(np.array_equal(sel,np.flatnonzero(f[a:b])+a) and on<=pub[a]<pub[b] and pub[a]<off,'coverage')
            # The previous policy action was produced at least 10 ms ago.
            # Obtain its active fields from that tick rather than an adjacent heartbeat.
            old=sel-1
            require((tx[k[old]]<st[sel]-3500000).all() and
                np.array_equal(prior.active(u[k[old]]),prior.active(u[ids-1])),'previous')
            use={}
            for guard in sorted(set([1450]+list(range(500,3501,50)))):
                at=st[sel]-guard*1000
                if np.any(at>=tx[ids]):continue
                (omega,down,q,v),j,i=observed(x,0,0,at)
                key=(j.tobytes(),i.tobytes())
                if key not in use:
                    feed=Feed(prior.Driver('zero'),False)
                    feed.driver.mode=False
                    y=np.stack([feed.action(True,omega[n],down[n],q[n],v[n],cmd[s],u[k[old[n]]] if n else None)
                                  for n,s in enumerate(sel)])
                    use[key]=prior.active(y-u[ids])
                err=use[key];hits=len(sel)-len(missed(err))
                summary.append(dict(clip=name,guard=guard,n=len(sel),hits=hits,hip=rms(err[:,:4]),leg8=rms(err[:,4:12]),
                   wheel=rms(err[:,12:]),minimum=int(np.min(tx[ids]-at)),pairs=digest(x.jt[j],x.it[i])))
                if guard in (1450,2000):
                    for n,r0 in enumerate(err):
                        ticks.append(dict(clip=name,guard=guard,n=n,mit=tx[ids[n]],cut=at[n],joint=x.jt[j[n]],imu=x.it[i[n]],
                            previous=tx[k[old[n]]],hit=int(len(missed(r0[None,:]))==0),hip=rms(r0[:4]),leg8=rms(r0[4:12]),wheel=rms(r0[12:])))
            sub={r['guard']:r['hits'] for r in summary if r['clip']==name}
            best=max(sub.values());winning=[v for v in sub if sub[v]==best]
            limits.append(dict(clip=name,n=len(sel),prior=sub[1450],period=sub[2000],best=best,
                       guards=' '.join(map(str,winning)),distinct=len(use)))
            print(name,len(sel),sub[1450],sub[2000],best,winning[0],winning[-1],len(use),flush=True)
    dump(dest/'余量.csv',summary);dump(dest/'逐拍.csv',ticks);dump(dest/'区间.csv',limits)
    put(dest/'来源.json',dict(plan=sha(HERE/'双毫秒.md'),source=sha(Path(__file__)),clock=sha(Path(tm.__file__))))
if __name__=='__main__':run(Path(sys.argv[1]))
