"""Retrospective decomposition of output MSE on matched nominal ticks. Never drives the physics."""
import math
import numpy as np
from .policy import score,prior,MS,require,matches
from .policy_forecast import Inputs, predict, measured


def align(t,events):
    require(np.all(np.diff(t)==10*MS),'grid')
    j=np.rint((events-t[0])/(10*MS)).astype(int)
    require(np.all((0<=j)&(j<len(t))) and np.all(np.diff(j)>0) and
            np.max(np.abs(t[j]-events))<250000,'missing slot')
    return j


def timed_hits(t,fired,events):
    j=align(t,events)
    n=int(fired[j].sum())
    return n,len(j)-n,int(fired.sum())-n


def shapley(v):
    """Four groups, interaction-symmetric shares. Inputs are errors, not successes."""
    require(len(v)==16 and np.isfinite(v).all(),'incomplete factorial')
    result=[]
    for bit in [1,2,4,8]:
        result.append(sum((v[n|bit]-v[n])/(4*math.comb(3,n.bit_count()))
                          for n in range(16) if not n&bit))
    np.testing.assert_allclose(sum(result),v[15]-v[0],atol=1e-12,rtol=1e-12)
    return np.array(result)


def swap(raw,c,sim,groups,group):
    t=c['t']
    use=t>=c['start']
    slot=align(sim['tick_ns'],t)
    require(slot.min()>0 and sim['fired'][slot].all() and
            np.array_equal(sim['walk'][slot],c['walk']),'unmatched switching or phase')
    request=sim['shaped'][slot]
    real=measured(raw,c)
    vi=sim['observation'][np.searchsorted(np.flatnonzero(sim['fired']),slot)]
    other=Inputs(vi[:,:3],vi[:,3:6],vi[:,6:22],vi[:,22:],sim['sim_mit'][slot-1])
    arr=[]
    known=np.ones(len(t),bool)
    for k in range(16):
        val=predict(real.replace(other,k),c['walk'],request,known)
        arr.append(prior.active(val))
    values=np.array(arr)
    error=values-prior.active(c['actual'])[None,:,:]
    simerr=values[15]-prior.active(sim['sim_mit'][slot])
    require(np.abs(simerr[use,:12]).max()<=1e-6 and np.abs(simerr[use,12:]).max()<=1e-5,
            'factorial does not reconstruct simulated targets')
    rows=[]
    selectors={'legs':range(12),'wheels':range(12,16),'front':[12,13],'rear':[14,15],
               'left':[12,14],'right':[13,15]}
    for label,mask in groups.items():
        for section,ids in selectors.items():
            mse=np.mean(error[:,mask][:,:,list(ids)]**2,axis=(1,2))
            parts=shapley(mse)
            rows.append(dict(group=group,stage=label,section=section,n=int(mask.sum()),real_mse=mse[0],
                sim_mse=mse[-1],imu=parts[0],legs=parts[1],wheels=parts[2],past_action=parts[3],
                previous_only_rmse=math.sqrt(mse[8]),state_only_rmse=math.sqrt(mse[7])))
    return values,rows


def timing(row,c,sim):
    t=c['t']; use=t>=c['start']
    slots=align(sim['tick_ns'],t[use])
    k=(sim['tick_ns']>=c['start'])&(sim['tick_ns']<c['end']+1500*MS)
    hit,missing,extra=timed_hits(sim['tick_ns'],sim['fired']&k,t[use])
    residual=(sim['tick_ns'][slots]-t[use])/MS
    return dict(**row,hit=hit,missing=missing,extra=extra,
         mode_mismatch=int(np.sum(c['walk'][use]!=sim['walk'][slots])),max_ms=float(abs(residual).max()),
         nominal_after=int((residual>0).sum()))


def one_packet(raw,c,guard):
    """Local sensitivity only. Use the first unexplained miss 2+ seconds into group one's plateau."""
    from .policy_forecast import conditional,measured
    default=measured(raw,c)
    ref=conditional(raw,c,'sync',guard,inputs=default)[0]
    i=np.flatnonzero((c['t']>=c['start']+2000*MS)&~matches(ref-c['actual']))[0]
    result=[]
    rawj=raw['state_board_ns']; rawi=raw['imu_board_ns'];stamp=c['t'][i]
    for joint in (0,1):
        for imu in (0,1,2):
            other=measured(raw,c,dict(state_skip=joint,imu_skip=imu))
            x=Inputs(*[k.copy() for k in default])
            for a,b in zip(x,other):
                a[i]=b[i]
            out=conditional(raw,c,'sync',guard,inputs=x)[0]
            err=out-c['actual']
            result.append(dict(index=int(i),relative_ms=(stamp-c['start'])/MS,
                   skip_joint=joint,skip_imu=imu,window_start=int(i),
                   joint_age_ms=(stamp-rawj[rawj.searchsorted(stamp)-1-joint])/MS,
                   imu_age_ms=(stamp-rawi[rawi.searchsorted(stamp)-1-imu])/MS,
                   window_hits=int(matches(err[i:i+5]).sum()),full_hits=int(matches(err[c['t']>=c['start']]).sum())))
    return result
