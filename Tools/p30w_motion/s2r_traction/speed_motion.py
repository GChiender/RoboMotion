"""Compare frozen velocity hypotheses on the exact archived C/D 16-transition windows."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_contact.history import convert
from s2r_contact import base_motion as old
from s2r_transfer.gravity import rotate
from .speed import causal,anchor,MS,W,inertial,wheel_observer,geom
from .speed_eval import b,estimates,pair_bounds,summarize_bound,vector_rmse,require,sha,write


def parts(pred):
    v=pred['leak']
    return dict(pred,xy=v*[1.,1.,0.],z=v*[0.,0.,1.])


def attach(t,rx,c,s,ref,stop=None):
    sel=(c>=max(t[0],ref))&(s>=rx[0])
    if stop is not None:sel&=c<=stop
    q=causal(t,rx,c[sel],s[sel])
    require((c[sel]-t[q]<=10*MS).all(),'age')
    return sel,q


def post(t,im,c,st,stop):
    for last in range(int(stop)+700*MS,int(min(stop+6000*MS,t[-1],c[-1]))+1,100*MS):
        lo=last-600*MS
        # Align the slice exactly with the anchor search grid by keeping one sample of history.
        if anchor_ok(t,im,c,st,last,lo):
            return last
    return None


def anchor_ok(t,im,c,st,last,lo):
    it=max(0,t.searchsorted(lo)-1)
    ic=max(0,c.searchsorted(lo)-1)
    try:
        return anchor(t[it:],im[it:],c[ic:],st[ic:],last+100*MS)==last
    except ValueError:
        return False


def observations(z,index,x,bot,freeze,name):
    t=z['imu_board_ns']; rx=z['imu_host_mono_ns']; im=z['imu']
    c=z['state_board_ns']; s=z['state_host_mono_ns']; st=z['state']
    first=index//2*2
    a=z['turn_command_board_ns'][first,0]
    stop=z['turn_command_board_ns'][first+int(name[0]=='D'),1]
    ref=anchor(t,im,c,st,a)
    lo=t.searchsorted(ref)-1
    end=t.searchsorted(x['t'][-1],'right')
    sl=slice(lo,end)
    use,q=attach(t[sl],rx[sl],c,s,ref,x['t'][-1])
    # Never use any data from the post window as part of the estimation prefix.
    tt,cc=t[sl],c[use]
    ix=cc.searchsorted(x['t'])
    assert np.array_equal(cc[ix],x['t']) and np.array_equal(st[use][ix],x['state'])
    assert s[use][0]>=max(s[c.searchsorted(ref)-1],rx[lo]) and s[use][ix[0]]>=s[c.searchsorted(a)-1]
    np.testing.assert_array_equal(tt[q[ix]],x['tu'][np.array([b.imu_index(x,i) for i in range(len(ix))])])
    obs=im[sl][q]
    rot=rotate(obs[:,6:],x['R'].T)[:,[3,0,1,2]]
    rot/=np.linalg.norm(rot,axis=1,keepdims=True)
    kin=wheel_observer(bot.model,st[use,:,0],st[use,:,1],rot,obs[:,3:6]@x['R'].T)
    acc,bias=inertial(t[:end],im[:end],ref)
    pred=parts({k:v[ix] for k,v in estimates(tt,acc[sl],q,kin,freeze).items()})
    k={k:v[ix] for k,v in kin.items() if k in ['kin','gap','allowance','axle']}
    # Support is an evaluation hypothesis, never an input to initialization.
    near=k['gap']<=.010
    high=(x['label']==1)&near
    bounds=[]
    for rule,mask in [('near',near),('high',high),('high_zero',high)]:
        pad=k['allowance'] if rule!='high_zero' else np.zeros_like(k['allowance'])
        low=pair_bounds(k['kin'],pad,mask)
        k['bound_'+rule]=low
        bounds.append(dict(source=name,rule=rule,**summarize_bound(low)))
    rows=[]
    for mode,v in pred.items():
        guess=k['kin'][:,:,:2]+v[:,None,:2]
        tang=k['axle'][:,:,[1,0]]*[1.,-1.]
        tang/=np.linalg.norm(tang,axis=2,keepdims=True)
        long=np.sum(tang*guess,axis=2)
        lat=np.sum(tang[:,:,[1,0]]*[1.,-1.]*guess,axis=2)
        for j,wh in enumerate(geom.LEGS):
            valid=high[:,j]
            rms=lambda u:float(np.mean(u[valid,j]**2)**.5) if valid.any() else None
            rows.append(dict(source=name,mode=mode,wheel=wh,high=int(sum(valid)),base_rms=vector_rmse(v),
                 long_rms=rms(long),lateral_rms=rms(lat),pad_rms=rms(k['allowance'])))
    check=post(t,im,c,st,stop) if name.endswith('R') or name.startswith('C') else None
    quiet={}
    if check:
        last=t.searchsorted(check)
        delta,_=inertial(t[:last],im[:last],ref)
        from .speed import integral
        for mode,tau in [('imu',None),('leak',freeze['leak'])]:
            vel=integral(t[lo:last],delta[lo:],tau)
            quiet[mode]=vector_rmse(vel[t[lo:last]>=check-100*MS])
    history={}
    for key in ['imu','state','target']:
        ts=z[key+'_board_ns']
        slh=slice(*ts.searchsorted([ref-600*MS,x['t'][-1]+1]))
        dh=np.diff(z[key+'_host_mono_ns'][slh])
        history[key]=dict(host20=int(sum(dh>20*MS)),host_max_ms=float(dh.max()/MS),
                           board_max_ms=float(np.diff(ts[slh]).max()/MS))
    proof=dict(source=name,anchor=int(ref),anchor_lead_ms=float((a-ref)/MS),bias=bias.tolist(),
          max_age_ms=float(np.max(x['t']-tt[q[ix]])/MS),through_center=history,post=check,post_last100=quiet)
    return dict(**k,**pred,t=x['t'],imu_t=tt[q[ix]],high=high),pred,proof,bounds,rows


def run_job(job):
    name,meta,raw,prev,src,oldpath,out,wheel,freeze=job
    path=raw if meta['index']>=0 else prev/meta['source']
    require(sha(path)==meta['source_sha256'],'source')
    z=dict(np.load(path)) if meta['index']>=0 else convert(path)[0]
    x=b.load(src,name)
    bot,par=b.model(wheel,'sr9')
    prior=oldpath/(name+'.npz')
    with np.load(prior) as archive:
        starts=archive['starts']
        oldlog=archive['logs']
    np.testing.assert_array_equal(starts,old.slices(x['label']))
    tr,pred,info,bounds,rows=observations(z,max(0,meta['index']),x,bot,freeze,name)
    info.update(source_sha256=sha(path),input_sha256=meta['sha256'],old_sha256=sha(prior),windows=len(starts))
    print(name,info,flush=True)
    errors=[]
    logs=[]
    for j,(k,load,i) in enumerate(starts):
        trial=[]
        for mode,vel in pred.items():
            with patch.object(b,'estimate',lambda m,d:vel[i].copy()):
                r=b.segment(bot,par,x,i,16,mode!='zero',False)
            e=r['q_or_v_error'][:,W[k]]
            np.testing.assert_array_equal(vel[i],r['initial_xyz_rate'][0])
            item=np.r_[vel[i],e]
            if mode=='zero':np.testing.assert_array_equal(oldlog[j,0],item)
            if mode=='all':np.testing.assert_allclose(oldlog[j,4],item,atol=1e-10,rtol=0.)
            trial.append(item)
            errors.append(dict(source=name,wheel=geom.LEGS[k],begin=int(x['t'][i]),label=int(load),mode=mode,
                wheel_mse=float(np.mean(e**2)),four_mse=float(np.mean(r['q_or_v_error'][:,W]**2)),
                gyro_mse=float(np.mean(r['gyro_error']**2)),base_norm=float(np.linalg.norm(vel[i]))))
        logs.append(trial)
    info.update(all_max_diff=float(abs(np.asarray(logs)[:,1]-oldlog[:,4]).max()))
    with (out/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,**tr,logs=logs,starts=starts,modes=list(pred))
    return info,bounds,rows,errors


def score(errors):
    scores=[]
    for group in ['D1','D2','C']+list(dict.fromkeys(r['source'] for r in errors)):
        for load in (-1,1):
            for mode in dict.fromkeys(r['mode'] for r in errors):
                rows=[r for r in errors if r['source'].startswith(group) and r['label']==load and r['mode']==mode]
                if not rows:continue
                rms=lambda k:float(np.mean([r[k] for r in rows])**.5)
                scores.append(dict(group=group,load=load,mode=mode,n=len(rows),target=rms('wheel_mse'),
                    four=rms('four_mse'),gyro=rms('gyro_mse')))
    return scores


def run(raw,prev,prior,freeze,out):
    src=prior/'转向输入'
    oldpath=prior/'平动初值'
    meta=json.loads((src/'inputs.json').read_text())['data']
    plan=json.loads((oldpath/'plan.json').read_text())
    frozen=json.loads(freeze.read_text())['tau']
    out.mkdir()
    write(out/'plan.json',dict(freeze=sha(freeze),old=sha(oldpath/'plan.json'),inputs=sha(src/'inputs.json'),
        code=sha(Path(__file__)),wheel=plan['wheel'],tau=frozen,model='sr9'))
    jobs=[(n,m,raw,prev,src,oldpath,out,plan['wheel'],frozen) for n,m in meta.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        info,lower,velocity,windows=zip(*pool.map(run_job,jobs))
    write(out/'clocks.json',info)
    flat=lambda a:[r for g in a for r in g]
    for name,v in [('条件下界',lower),('轮底假设',velocity),('逐窗',windows)]:b.csv_out(out/(name+'.csv'),flat(v))
    b.csv_out(out/'初值对照.csv',score(flat(windows)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
