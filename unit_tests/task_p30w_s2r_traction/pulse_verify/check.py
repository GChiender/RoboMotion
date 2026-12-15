"""Redundant audit. No import of pulse, drive, task, contrast or segment."""
import csv,json,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_traction.grid import plant,st
from s2r_contact.history import convert
from s2r_transfer.gravity import initial
from s2r_rgb.inputs import sha
D=st.dyn
threshold=1e-9


def compute_effort(u,q,v):
    pos,vel,ff,kp,kd,cap=np.moveaxis(u,2,0)
    return np.maximum(-cap,np.minimum(cap,ff+(pos-q)*kp+(vel-v)*kd))


def integration(x,spec,z):
    bot,par=plant(*spec)
    t=x['t']
    origin=D.ground_height
    def height(model,data):
        if z is not None:data.qvel[:3]=z[lo]
        return origin(model,data)
    window=[]
    lag=D.parameter_arrays(par)[0]
    assert (bot.limits>=x['u'][:,:,5]).all()
    for lo in range(0,len(t)-100,100):
        ts=t[lo:lo+101]
        p=np.flatnonzero((x['tu']<=ts[0])&(x['hu']<=x['hs'][lo]))[-1]
        prep=initial(dict(imu=x['imu'][p],q=x['state'][lo,:,0],dq=x['state'][lo,:,1]),x['R'])
        # Reintegrate from all available MIT history, recompute motor force at each physics tick.
        keep=x['tc']<=ts[-1]
        with patch.object(D,'ground_height',height):
            res=D.simulate(bot,int(ts[0]),int(ts[-1]),prep,x['tc'][keep],x['u'][keep],par)
        tick=res['t_ns']
        act=np.searchsorted(x['tc'],tick[:,None]-lag,'right')-1
        cmd=x['u'][act,np.arange(16)]
        effort=compute_effort(cmd,res['q'],res['dq'])
        np.testing.assert_allclose(effort,res['tau'],atol=1e-12,rtol=0)
        # Two samples spanning each board tick. Last step exactly matches end.
        left=tick.searchsorted(ts,'right')-1
        right=np.minimum(left+1,len(tick)-1)
        w=(ts-tick[left])/np.maximum(1,tick[right]-tick[left])
        velocity=res['dq'][left]+w[:,None]*(res['dq'][right]-res['dq'][left])
        window.append(np.diff(np.stack([velocity,effort[left]],axis=2),axis=0))
    return np.concatenate(window)


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def work(job):
    name,src,prev,raw,pulse,zdir=job
    info=json.loads((src/'inputs.json').read_text())['data'][name]
    path=src/info['file']
    assert sha(path)==info['sha256']
    x=dict(np.load(path))
    y=dict(np.load(pulse/(name+'.npz')))
    p=raw if name.startswith('D') else prev/info['source']
    assert sha(p)==info['source_sha256']
    d=dict(np.load(p)) if name.startswith('D') else convert(p)[0]
    state=d['state_board_ns']; target=d['target_board_ns']
    t=x['t']
    np.testing.assert_array_equal(state[state.searchsorted(t)],t)
    np.testing.assert_array_equal(d['state'][state.searchsorted(t)],x['state'])
    np.testing.assert_array_equal(d['target'][target.searchsorted(x['tc']),:,:6],x['u'])
    u=d['target'][:,:,:6]
    changed=(np.abs(np.diff(u,axis=0))>threshold).any(axis=-1)
    ids=np.where(changed.any(axis=1))[0]+1
    edge_times=target[ids]
    within=(edge_times>=t[0])&(edge_times<t[-1])
    candidates=ids[within]
    assert np.all(changed[candidates-1])
    gaps=np.diff(edge_times)[np.where(within)[0]-1]
    assert np.all(gaps<30000000)
    keep=[];skip={'cross':0,'partial':0,'later':0}; ind=[]
    for ci in candidates:
        q=t.searchsorted(target[ci])
        l,r=q-4,q+8
        if l<0 or r>((len(t)-1)//100)*100:
            skip['partial']+=1;continue
        if l//100!=(r-1)//100:
            skip['cross']+=1;continue
        prevtime,nexttime=edge_times[ids.searchsorted(ci)+np.array([-1,1])]
        assert t[l]>prevtime
        if t[r]>=nexttime:
            skip['later']+=1;continue
        ind.append(np.arange(l,r+1));keep.append(ci)
    keep=np.array(keep);ind=np.array(ind)
    np.testing.assert_array_equal(y['edge_ns'],target[keep])
    dt=(t[ind]-target[keep,None])/1e6
    np.testing.assert_array_equal(y['elapsed_ms'],dt[:,1:])
    raw_prev=x['state'][ind[:,3]]
    du=compute_effort(u[keep],raw_prev[:,:,0],raw_prev[:,:,1])-compute_effort(u[keep-1],raw_prev[:,:,0],raw_prev[:,:,1])
    np.testing.assert_array_equal(du,y['effort'])
    measured=np.diff(x['state'][:,:,1:3],axis=0)
    models=json.loads((pulse.parent/'接触辨识/frozen.json').read_text())['models']
    z=np.load(zdir/(name+'.npz'))['z']
    rows=read_csv(pulse/'逐轴峰值.csv')
    delayed_host=d['state_host_mono_ns'][state.searchsorted(t[ind[:,3]])]>d['target_host_mono_ns'][keep]
    counted=[]
    max_diff=0.
    for model in ['measured','sr9','contact']:
        diff=measured if model=='measured' else integration(x,models[model],z if model=='contact' else None)
        for k,ch in enumerate(('velocity','torque')):
            dy=diff[ind[:,:-1],:,k]
            err=abs(y[model+'_'+ch]-dy).max()
            max_diff=max(max_diff,err)
            assert err<1e-10,(model,ch,err)
            for j,n in enumerate(D.JOINTS):
                row,=[r for r in rows if (r['source'],r['channel'],r['model'],r['joint'])==(name,ch,model,n)]
                assert int(row['n'])==len(keep) and int(row['changes'])==len(candidates) and not int(row['isolated'])
                def calc(ix):
                    vec=du[ix,j]
                    corr=(vec@dy[ix,:,j])/(vec@vec)
                    ixp=np.argmax(corr[3:])+3
                    return corr,ixp,np.median(dt[ix,ixp+1])
                c,index,peak=calc(slice(None))
                left,right=np.array_split(np.arange(len(keep)),2)
                _,jl,first=calc(left)
                _,jr,last=calc(right)
                delays=dt[:,index+1]
                assert int(row['offset'])==index-3
                expected=dict(peak_ms=peak,p10_ms=np.quantile(delays,.1),p90_ms=np.quantile(delays,.9),
                        projection=c[index],pre_abs=np.max(np.abs(c[:3])))
                for a,b in expected.items():np.testing.assert_allclose(float(row[a]),b,atol=1.e-10,rtol=0.)
                split=max(abs(float(row['first_ms'])-first),abs(float(row['last_ms'])-last))
                counted.append(dict(source=name,model=model,channel=ch,joint=n,n=len(keep),peak_ms=peak,
                  offset=index-3,projection=c[index],prior=np.max(abs(c[:3])),first_ms=first,last_ms=last,
                  first_bin=jl-3,last_bin=jr-3,half_ms_error=split,midpoint=float(np.median((dt[:,index]+delays)*.5))))
    check=dict(name=name,samples=len(t),release=len(candidates),kept=len(keep),skip=skip,delayed_host=int(sum(delayed_host)),
           max_abs_error=float(max_diff),windows=(len(t)-1)//100,min_interval_ms=float(min(gaps)/1e6),
           max_interval_ms=float(max(gaps)/1e6),max_jitter_ms=float(np.abs(np.diff(t)*1e-6-2).max()),
           release_to_first_ms=np.quantile(dt[:,4],[0,.5,1]).tolist(),npz=sha(pulse/(name+'.npz')))
    print(check,flush=True)
    return check,counted


def run(src,prev,raw,pulse,zdir,dest):
    files=sorted(p.stem for p in pulse.glob('*.npz'))
    assert len(files)==8
    with ProcessPoolExecutor(max_workers=3) as pool:
        scans,results=zip(*pool.map(work,[(k,src,prev,raw,pulse,zdir) for k in files]))
    rows=[r for seq in results for r in seq]
    with (dest/'peak.csv').open('x') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader();table.writerows(rows)
    with (dest/'clock.json').open('x') as f:json.dump(dict(scans=scans,design=sha(pulse/'design.json'),
       table=sha(pulse/'逐轴峰值.csv'),script=sha(Path(__file__))),f,indent=2)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
