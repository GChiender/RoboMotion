"""Unconditioned coverage first. Never replace a missing wheel pair by a stationary observation."""
import numpy as np
from .speed_math import MS,flow,trail,block,heading
BASE=['mid','low','two','pair','screened']
def norm(z):return np.linalg.norm(z,axis=-1)
def rms(z):return np.sqrt(np.mean(z*z)) if len(z) else None
def avg(z):return float(np.mean(z)) if len(z) else None
def val(z):return float(z) if np.isfinite(z) else None

def tables(t,x,y,v,load,ts,truth,real,geom,fk,sy,extras,lo,lo_s,d,ds,acc,info):
    on,off=info['on'],info['off']
    clip=info['clip']
    metadata=dict(clip=clip,kind=info['kind'])
    launch=t>=on
    mid=(t>=on+1000*MS)&(t<off-500*MS)
    windows=[('run',launch),('mid',mid)]
    headings=lambda stream,data:heading((x if stream=='measured' else y)[:,3:7],data)
    truth_body=headings('sim',v)
    metrics=[];coverage=[];deltas=[];detail=[];traces=[]
    samples=dict(measured=dict(fk,**extras),sim=sy)
    for side,variants in samples.items():
        hw=side=='measured'
        mask=lo if hw else lo_s
        z=real if hw else geom
        gap=d if hw else ds
        sig=np.isfinite(variants['screened'][:,0])
        body={k:headings(side,u) for k,u in variants.items()}
        for phase,select in windows:
            meta=dict(**metadata,side=side,phase=phase)
            ok=select&np.isfinite(gap)
            row=dict(**meta,n=select.sum(),low_one=(mask[select].sum(1)==1).sum(),low_pair=ok.sum(),
                 screened=(sig&select).sum(),gap_p50=np.median(gap[ok]) if ok.any() else None,
                 gap_p95=np.percentile(gap[ok],95) if ok.any() else None,
                 spread_mm=np.median(np.ptp(z[select],axis=1))*1e3,
                 multi_support=None,tp=None,fp=None,fn=None)
            if not hw:
                a,b=mask[select],truth[select]
                row.update(multi_support=(b.sum(1)>1).sum(),tp=(a&b).sum(),fp=(a&~b).sum(),fn=(~a&b).sum())
            coverage.append(row)
            for method,p in body.items():
                valid=np.isfinite(p).all(1)&select
                est=p[valid]
                reference=truth_body[valid]
                error=est-reference
                metrics.append(dict(**meta,method=method,total=int(select.sum()),valid=valid.sum(),
                   est_x=avg(est[:,0]),est_y=avg(est[:,1]),sr9_x=avg(reference[:,0]),sr9_y=avg(reference[:,1]),
                   sr9_gap_x=rms(error[:,0]),sr9_gap_y=rms(error[:,1]),sr9_gap_xy=rms(norm(error)),
                   speed_rms=rms(norm(est)),sr9_rms=rms(norm(reference))))
        for a0 in np.flatnonzero(launch)[::10]:
            rec=dict(**metadata,side=side,ns=t[a0],ms=(t[a0]-on)/MS,sim_ns=ts[a0],gap=val(gap[a0]),
                     sr9_x=truth_body[a0,0],sr9_y=truth_body[a0,1])
            for method in BASE:
                for i,label in enumerate('xy'):rec[method+'_'+label]=val(body[method][a0,i])
            for j,wh in enumerate(['FL','FR','RL','RR']):
                rec[wh+'_mm']=(z[a0,j]-z[a0].min())*1000
                rec[wh+'_N']=None if hw else load[a0,j]
            traces.append(rec)
    from s2r_traction.speed import rotate
    J=flow(rotate(x[:,[4,5,6,3]]),x[:,7:10])
    for dur in (40,120,240):
        i,j=block(t,on,off,dur)
        for smooth in (0,10):
            delta=(lambda z:trail(z,j)-trail(z,i)) if smooth else (lambda z:z[j]-z[i])
            finite={k:delta(z) for k,z in acc.items()}
            gain=np.linalg.svd(delta(J),compute_uv=False)[:,0]
            for side,variants in samples.items():
                hw=side=='measured'
                baseline=finite[0] if hw else delta(v)
                for method,p in variants.items():
                    got=delta(p)
                    valid=np.isfinite(got).all(1)
                    if hw:
                        early=norm(got-finite[-10])
                        late=norm(got-finite[10])
                    error=norm(got-baseline)
                    for phase,select in windows:
                        keep=select[i]&select[j]
                        ok=keep&valid
                        obs=error[ok]
                        fix=baseline[ok]
                        zero=norm(fix)
                        bias=got[ok]-fix
                        deltas.append(dict(**metadata,side=side,method=method,phase=phase,duration_ms=dur,tail=smooth,
                                 total=keep.sum(),valid=ok.sum(),gap_xy=rms(obs),gap_zero=rms(zero),
                                 gap_x=rms(bias[:,0]),gap_y=rms(bias[:,1]),predicted=rms(norm(got[ok])),
                                 lower_100=rms(np.maximum(obs-.1*gain[ok],0)) if hw else None,
                                 lower_600=rms(np.maximum(obs-.6*gain[ok],0)) if hw else None,
                                 before_10=rms(early[ok]) if hw else None,after_10=rms(late[ok]) if hw else None,
                                 better_zero=np.sum(obs<zero)))
                    if dur==120 and not smooth and method in BASE:
                        for b,e in enumerate(got):
                            detail.append(dict(**metadata,side=side,method=method,start_ns=t[i[b]],end_ns=t[j[b]],
                                start_ms=(t[i[b]]-on)/MS,elapsed_ms=(t[j[b]]-t[i[b]])/MS,valid=int(valid[b]),
                                est_dx=val(e[0]),est_dy=val(e[1]),ref_dx=baseline[b,0],ref_dy=baseline[b,1],
                                norm_xy=val(error[b]),zero_xy=norm(baseline[b]),gain=gain[b] if hw else None))
    return metrics,coverage,deltas,detail,traces
