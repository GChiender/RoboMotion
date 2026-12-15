"""Orthogonal signal accounting and a command-only inter-turn intervention."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
from s2r import yaw
from s2r.native import record
from .phase import (read,MS,WHEELS,LEGS,frequency,project,independent,
                    require,part,contact,policy_closed,sha,write,csv_out)


def decomposition(a,b):
    """Parseval: DC, unequal Fourier magnitudes, disagreement of phase at equal frequency bins."""
    require(a.shape==b.shape and len(a)>1 and np.isfinite(a+b).all(),'signal')
    n=len(a)
    x,y=np.fft.rfft(a,axis=0,norm='forward'),np.fft.rfft(b,axis=0,norm='forward')
    w=np.full((len(x),1),2.)
    if n%2==0:w[-1]=1.
    bias=abs(x[0]-y[0])**2
    w[0]=0.
    magnitude=w*(abs(x)-abs(y))**2
    phase=2*w*np.maximum(0.,abs(x)*abs(y)-(x*y.conj()).real)
    f=np.fft.rfftfreq(n,.02)
    centered=(f>=1)&(f<=4)
    direct=np.mean((a-b)**2,axis=0)
    total=bias+magnitude.sum(0)+phase.sum(0)
    np.testing.assert_allclose(total,direct,atol=1e-11,rtol=1e-12)
    sa,sb=np.std(a,axis=0),np.std(b,axis=0)
    scale=(sa-sb)**2
    return dict(mse=direct,bias2=bias,spectrum2=magnitude.sum(0),phase2=phase.sum(0),
           band_phase2=phase[centered].sum(0),scale2=scale,shape2=np.maximum(direct-bias-scale,0.),
           std_real=sa,std_prediction=sb,bias=b.mean(0)-a.mean(0))


def windows(t,edges):
    result={'entire':np.ones(len(t),bool)}
    for a,b in edges:
        side='L' if len(edges)==1 or (a==edges[0,0]) else 'R'
        result[side+'_center']=part(t,(a,b))
        sec=1000*MS
        for label,lo,hi in [('start',a,a+sec),('early',a+sec,a+3*sec),('mid',a+3*sec,a+5*sec),
                ('late',a+5*sec,b-sec),('finish',b-sec,b),('release',b,b+sec)]:
            result[side+'_'+label]=(t>=lo)&(t<hi)
    if len(edges)==2:result['pause']=(t>=edges[0,1])&(t<edges[1,0])
    return result


def wrap(rad):
    return np.angle(np.exp(1j*rad))


def phasor(t,x,hz):
    """Tapered two-second projections every half second, no retiming."""
    t=t-t[0]
    centers=np.arange(1,t[-1]-1+1e-8,.5)
    require(len(centers)>=3 and len(t)==len(x),'short')
    w=(1+np.cos(np.pi*np.clip(t[None,:]-centers[:,None],-1.,1.)))/2.
    w=w/w.sum(1,keepdims=True)
    c=x[None,:,:]-(w@x)[:,None,:]
    rms=np.sqrt(np.sum(c*c*w[:,:,None],axis=1))
    z=2*np.einsum('ij,ijk,j->ik',w,c,np.exp(-2j*np.pi*hz*t))
    valid=(abs(z)>1.e-6)&(abs(z)>.25*rms)
    return centers,z,valid


def paired(a,b):
    ct,x,ok=a
    bt,y,good=b
    require(np.array_equal(ct,bt),'phase windows')
    result=[]
    for i in range(x.shape[1]):
        mask=ok[:,i]&good[:,i]
        s=dict(windows=len(ct),strong=int(mask.sum()),span=float(ct[-1]-ct[0]),
               start_deg=None,drift_deg=None,end_deg=None,advance_deg_s=None)
        if mask.all():
            raw=np.angle(y[:,i]*np.conj(x[:,i]))
            un=np.unwrap(raw)
            drift=np.degrees(un[-1]-un[0])
            s.update(start_deg=float(np.degrees(raw[0])),end_deg=float(np.degrees(raw[-1])),
               drift_deg=float(drift),advance_deg_s=float(drift/s['span']))
        result.append(s)
    return result


def resize(raw,a,b,delta):
    """Alter only intervening zero packets and shift all following commands by whole periods."""
    t=raw['cmd_board_ns'];v=raw['cmd']
    i,j=t.searchsorted([a,b])
    tick=20*MS
    require(delta%tick==0 and b+delta>a and t[i]==a and t[j]==b and not v[i:j].any(),'idle')
    if not delta:return raw
    if delta>0:
        pre=t[:j]
        mid=b+np.arange(delta//tick)*tick
    else:
        pre=t[t<b+delta]
        mid=t[:0]
    c=np.r_[pre,mid,t[j:]+delta]
    cmd=np.vstack([v[:len(pre)],np.zeros((len(mid),3)),v[j:]])
    require(len(c)==len(cmd) and (np.diff(c)>0).all(),'command clock')
    return dict(cmd_board_ns=c,cmd=cmd)


def intervention(job):
    inputs,folder,out,k,ms=job
    raw,y,lag,*_=read(inputs,'D1')
    src=folder/('D1_'+k+'.npz')
    v=dict(np.load(src))
    cmd=policy_closed.bare(raw)
    end=y['edges'][0,1]; start,stop=y['edges'][1]
    delta=ms*MS
    modified=resize(cmd,end,start,delta)
    periods=ms//20
    t=v['board'][0]+np.arange(len(v['board'])+periods)*20*MS
    engine=independent(modified,t,lag,v['params'])
    sim=[]
    for _ in t:
        sim.append(record(engine))
        engine.step(None)
    sim=np.array(sim)
    i=t.searchsorted(min(start,start+delta),'left')
    np.testing.assert_array_equal(v['sim'][:i],sim[:i])
    if ms==0:np.testing.assert_array_equal(v['sim'],sim)
    ax=[list(v['axis_names']).index(z) for z in contact.NAMES]
    measured=project(sim,ax)
    yaw_rad=yaw(sim[:,[4,5,6,3]])
    a=part(v['board'],(start,stop))
    b=part(t,(start+delta,stop+delta))
    np.testing.assert_array_equal(t[b]-delta,v['board'][a])
    shaped_error=float(abs(v['shaped'][a.repeat(2)]-engine.shaped[b.repeat(2)]).max())
    require(shaped_error<=1e-12,'changed middle plateau')
    w=v['predict'][a][:,WHEELS]
    z=measured[b][:,WHEELS]
    r=frequency(w)
    settings=paired(phasor(np.arange(len(z))*.02,w,r),phasor(np.arange(len(z))*.02,z,r))
    msg=[s['start_deg'] for s in settings if s['start_deg'] is not None]
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(sim[:,4:6]**2,1),-1.,1.)))
    rm=lambda d:float(np.sqrt(np.mean(d**2)))
    row=dict(model=k,add_ms=ms,hold_ms=float((start-end+delta)/MS),frequency=frequency(z),
        stable=bool(tilt.max()<45 and sim[:,2].min()>.25),peak_tilt=float(tilt.max()),prefix=i,shaped_error=shaped_error,
        leg_rmse=rm((v['predict'][a]-measured[b])[:,LEGS]),wheel_rmse=rm(w-z),
        yaw_right_deg=float(np.degrees(yaw_rad[t.searchsorted(stop+delta)]-yaw_rad[t.searchsorted(start+delta)])),
        phase_deg=float(np.degrees(np.angle(np.mean(np.exp(1j*np.radians(msg)))))) if len(msg)==4 else None)
    d=out/(k+'_'+str(ms)+'.npz')
    with d.open('xb') as f:
        np.savez_compressed(f,board=t,sim=sim,command_ns=modified['cmd_board_ns'],se2=modified['cmd'],shaped=engine.shaped,
             delta_ns=delta,edges=y['edges']+[[0,0],[delta,delta]],axis_names=v['axis_names'])
    return dict(row,file=d.name,sha256=sha(d))


def run(inputs,folder,out):
    out.mkdir()
    conditions=sorted(set(range(-600,1401,100))|{20})
    write(out/'design.json',dict(method='D1 only, right turn idle duration',script=sha(Path(__file__)),
        input=sha(folder/'bank.json'),shift_ms=conditions))
    specs=[(inputs,folder,out,k,ms) for k in ['sr9','selected'] for ms in conditions]
    with ProcessPoolExecutor(max_workers=5) as pool:rows=list(pool.map(intervention,specs))
    csv_out(out/'间歇.csv',rows)


if __name__=='__main__':
    *src,folder,out=map(Path,sys.argv[1:])
    run(tuple(src),folder,out)
