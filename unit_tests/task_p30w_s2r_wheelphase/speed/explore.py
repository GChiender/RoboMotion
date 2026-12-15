from s2r_wheelphase.speed_run import *
jobs,files=rec.records()
with ProcessPoolExecutor(5,mp_context=get_context('fork')) as pool:
 for t0 in pool.map(collect,[rec.extract(*j) for j in jobs]):
    globals().update(t0)
    print(info,flush=True)
    select=(t>=info['on'])
    print('tgt',heading(y[:,3:7],v)[select].mean(0).round(3),flush=True)
    i,j=block(t,info['on'],info['off'],120)
    rms=lambda a:np.sqrt(np.nanmean(np.sum(a*a,axis=1))).round(3)
    dv=acc[0][j]-acc[0][i]
    print('dv',rms(dv))
    for n,p in sy.items():
        e=(p-v)[select]
        if n in fk:
            q=fk[n]
            print(n,rms(e),np.nanmean(heading(x[:,3:7],q)[select],0).round(3),rms(q[j]-q[i]-dv),np.isfinite(q[select,0]).mean().round(3),flush=True)
        else:print(n,rms(e))
