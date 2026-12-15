"""Velocity estimates with force and translation truth kept on the scoring side."""
from pathlib import Path
import json,sys
from itertools import combinations as pairs
import numpy as np
from s2r_contact import body as b
from .speed import (MS,TAU,anchor,inertial,integral,combinations,wheel_observer)
from .speed_sim import phase,package,write,sha,require


def pair_bounds(p,r,m):
    out=np.full(len(p),-np.inf)
    for i,j in pairs(range(4),2):
        ok=m[:,i]&m[:,j]
        d=np.linalg.norm(p[:,i,:2]-p[:,j,:2],axis=1)
        out[ok]=np.maximum(out[ok],np.maximum(0.,(d-r[:,i]-r[:,j])[ok]*.5))
    return np.where(np.isfinite(out),out,np.nan)


def vector_rmse(x):
    return float(np.sqrt(np.mean(np.sum(x*x,axis=1))))


def estimates(t,a,q,kin,freeze=None):
    com=kin['com']
    pred=dict(zero=np.zeros_like(com),all=kin['roll'],com=com,imu=integral(t,a,None)[q])
    for tau in TAU:
        hp,mixed=combinations(t,a,q,com,tau)
        for key,val in [('leak',hp),('mix',mixed)]:
            if freeze is None:pred[key+str(tau)]=val
            elif freeze[key]==tau:pred[key]=val
    return pred


def summarize_bound(bound,actual=None):
    valid=np.isfinite(bound)
    v=bound[valid]
    r=dict(samples=len(bound),pairs=len(v),over50=int(sum(v>.05)),p50=None,p95=None)
    if len(v):
        r.update(p50=float(np.median(v)),p95=float(np.quantile(v,.95)))
    if actual is not None:
        r.update(violations=int(sum(v>actual[valid]+1e-10)),
                 false50=int(sum((v>.05)&(actual[valid]<=.05))))
    return r


def coords(data,offset):
    ti=data['imu_t'][offset::10]
    im=data['imu'][offset::10]
    t=data['t']
    state=np.zeros((len(t),16,7))
    state[:,:,1]=data['dq']
    state[:,:,5]=4096
    end=anchor(ti,im,t,state,data['edges'][0,0])
    lo=ti.searchsorted(end)-1
    use=t>=end
    q=ti[lo:].searchsorted(t[use],'right')-1
    acc,bias=inertial(ti,im,end)
    return ti[lo:],acc[lo:],bias,im[lo:][q],q,use,end


def one(data,out,g):
    d=dict(np.load(data))
    t,a,bias,im,q,mask,end=coords(d,0)
    m=b.model([1.,0.,1.,0.,0.],'sr9')[0].model
    # The model here supplies only geometry and masses. No base state, contacts or truth feedback.
    def wheel(rot,ang):
        return wheel_observer(m,d['q'][mask],d['dq'][mask],rot,ang)
    kin=wheel(im[:,[9,6,7,8]],im[:,3:6])
    v=estimates(t,a,q,kin)
    lo=d['imu_t'].searchsorted(t[0])
    _,avg=package(d['world_acc'][lo:],10)
    v['avg_ideal']=integral(t,np.vstack([[0.,0.,0.],avg]),None,True)[q]
    # This branch uses the 2 ms synchronized simulated IMU, solely to test geometry.
    sync=wheel(d['att'][mask],d['omega'][mask])
    vt=d['vt'][mask]
    slip=d['truth_slip'][mask,:,:2]
    force=d['force'][mask]
    active=force>=35.
    clock=d['t'][mask]
    left,right=phase(clock,d['edges'])
    center=left|right
    rows=[]
    bounds=[]
    for side,sel in [('L',left),('R',right),('LR',center)]:
        good=(active&sel[:,None])
        for mode,est in v.items():
            e=(est-vt)[sel]
            se=(est[:,None,:2]+kin['kin'][:,:,:2]-slip)[good]
            rows.append(dict(group=g,side=side,method=mode,n=int(sum(sel)),rmse=vector_rmse(e),
                x=float(np.mean(e[:,0]**2)**.5),y=float(np.mean(e[:,1]**2)**.5),
                z=float(np.mean(e[:,2]**2)**.5),n_contact=len(se),slip_rmse=vector_rmse(se),
                slip_true=vector_rmse(slip[good]),slip_p95=float(np.quantile(np.linalg.norm(slip[good],axis=1),.95))))
        for kind,p in [('sync',sync),('asof',kin)]:
            for rule,support in [('force',active),('near',p['gap']<=.010)]:
                low=pair_bounds(p['kin'],p['allowance'],support)
                ref=np.max(np.linalg.norm(slip,axis=2)*active*support,axis=1)
                bounds.append(dict(group=g,side=side,kind=kind,rule=rule,
                     **summarize_bound(low[sel],ref[sel]),
                     invalid_support=int(sum((support&~active).any(axis=1)&sel&np.isfinite(low)))))
    if g==1:
        freeze={}
        for key in ['leak','mix']:
            scores={u:vector_rmse((v[key+str(u)]-vt)[center]) for u in TAU}
            freeze[key]=min(scores,key=scores.get)
        write(out/'freeze.json',dict(tau=freeze,source=sha(data),grid=TAU,criterion='group 1 LR vector RMSE',
               controls=['zero','all','com','imu','leak','mix'],code=sha(Path(__file__))))
    else:freeze=json.loads((out/'freeze.json').read_text())['tau']
    model=estimates(t,a,q,kin,freeze)
    alias=[]
    for offset in range(10):
        tt,aa,_,_,qq,sel,_=coords(d,offset)
        good=np.logical_or(*phase(d['t'][sel],d['edges']))
        for mode,k in [('imu',None),('leak',freeze['leak'])]:
            err=(integral(tt,aa,k)[qq]-d['vt'][sel])[good]
            alias.append(dict(group=g,offset_us=500*offset,method=mode,rmse=vector_rmse(err)))
    with (out/f'观测{g}.npz').open('xb') as f:
        np.savez_compressed(f,t=clock,imu_t=t[q],truth=vt,force=force,slip=slip,center=center,
             bias=bias,anchor=end,avg_ideal=v['avg_ideal'],**model,
             **{k:kin[k] for k in ['kin','gap','allowance']})
    print('selected',freeze,'bias',bias,'gate ms',(d['edges'][0,0]-end)*1e-6)
    print([(r['method'],round(r['rmse'],5)) for r in rows if r['side']=='LR'])
    print(bounds[-4:])
    return rows,bounds,alias


def run(sim,out):
    out.mkdir()
    proof=json.loads((sim/'sim.json').read_text())
    for item in proof['rows']:
        require(sha(sim/item['file'])==item['sha256'],'simulation source')
    groups=[one(sim/f'sim{g}.npz',out,g) for g in [1,2]]
    for name,seq in zip(['仿真误差','仿真下界','采样相位'],zip(*groups)):
        b.csv_out(out/(name+'.csv'),seq[0]+seq[1])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
