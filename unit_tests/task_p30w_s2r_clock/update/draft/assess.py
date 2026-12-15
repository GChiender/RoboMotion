"""Score frozen clock rules against raw historical telemetry. Simulations never ingest later states."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,numpy as np
from s2r_initial.state import source,history,p,yaw
from s2r_initial.state_score import compare,signed
from s2r_initial.state_eval import ranges
from s2r_contact.catalog import write,sha,csv_out,read,load
from .timing import require,MODES,MS,anchor,pair,observed
from . import engine


def transition(actual,simulated):
    require(actual.shape==simulated.shape and np.array_equal(actual[:,1],simulated[:,1]),'different switching sequence')
    return simulated[:,0]-actual[:,0]


def fixed_frames(t,v):
    a,b=t.searchsorted(v)
    require(0<=a<b<=len(t),'window')
    return int(a),int(b)


def targets(t,v):
    i=t.searchsorted(v,'right')-1
    require(np.all(i>=0) and np.all(np.diff(t)>0),'range')
    return i


def setup(inputs,n,edge,age):
    raw,b=source(inputs,n)
    i=0
    if age:
        i=int(b['board'].searchsorted(b['edges'][edge,0]+age*MS))
        est=history(raw,b,i)[0]
        a=est['times']
    else:
        est=None
        a=observed(raw,int(b['board'][0]))
    clock=anchor(a,int(b['board'][i]))
    return raw,b,i,est,clock


def windows(b,i,j):
    t=b['board']
    if i:
        end=int(b['edges'][j+1,0]) if j+1<len(b['edges']) else int(t[-1])+1
        slots=ranges(t,i,b['edges'][j],end)
        return {k:(a,z+1) for k,(a,z) in slots.items() if k in ('200','1000','long','release','all')}
    result={'whole':(0,len(t))}
    for k,(l,r) in enumerate(b['edges']):
        cap=b['edges'][k+1,0] if k+1<len(b['edges']) else t[-1]+1
        for key,v in [('onset',(l,l+1000*MS)),('steady',(l+1000*MS,r-1000*MS)),
                      ('release',(r,min(cap,r+1500*MS)))]:
            result[key+str(k)]=fixed_frames(t,v)
    return result


def rms(v):return float(np.mean(v**2)**.5)


def quality(raw,b,i,z):
    e,g,causal,tilt,stable=compare(b,i,z['sim'])
    t=z['board'];base=int(t[0])
    im=np.interp(t-base,raw['imu_board_ns']-base,yaw(raw['imu'][:,6:10]))
    sim=yaw(z['sim'][:,[4,5,6,3]])
    heading=np.degrees((sim-sim[0])-(im-im[0]))
    actual=targets(raw['target_board_ns'],t[1:])
    require(max(t[1:]-raw['target_board_ns'][actual])<=4*MS,'stale comparator')
    cmd=raw['target'][actual][:,b['order'].argsort(),:6]
    mit=z['mit'][targets(z['ticks'],t[1:])]-cmd
    return e,g,tilt,heading,causal,mit,stable


def score(quality,lo,hi):
    errors,g,tilt,heading,causal,mit,stable=quality
    sl=slice(lo,hi)
    u=mit[max(0,lo-1):hi-1]
    e=errors[sl];axis=np.mean(e**2,axis=0)**.5
    gy=np.mean(g[sl]**2,axis=0)**.5
    return dict(n=hi-lo,leg=rms(e[:,p.LEGS]),wheel=rms(e[:,p.WHEELS]),tilt=rms(tilt[sl]),peak=tilt[sl].max(),
         yaw=rms(heading[sl]),yaw_prior=rms(causal[sl]),end=heading[hi-1],gyro=rms(g[sl]),gx=gy[0],gy=gy[1],gz=gy[2],
         axes=int(sum(axis<=p.LIMIT)),stable=int(stable[sl].all()),mit_q=rms(u[:,:12,0]),mit_dq=rms(u[:,12:,1])),axis


def clocks(raw,z):
    t=z['board'];s=raw['target_board_ns'];x=raw['target']
    truth=np.flatnonzero(np.diff(x[:,:,:2],axis=0).any(axis=(1,2)))+1
    truth=truth[(s[truth]>=t[0])&(s[truth]<t[-1])]
    calls=z['ticks'][z['fire']]
    real=s[truth]
    r=pair(real,calls)
    lo=s.searchsorted(t[0])-1
    actual=x[truth,3,4]==3.
    prev=x[lo,3,4]==3.
    piv=actual!=np.r_[prev,actual[:-1]]
    exp=np.column_stack([real[piv],actual[piv]])
    switch=np.flatnonzero(np.diff(z['walking']))+1
    obs=np.column_stack([z['ticks'][switch],z['walking'][switch]])
    valid=exp.shape==obs.shape and np.array_equal(exp[:,1],obs[:,1])
    d=transition(exp,obs)/MS if valid else []
    return dict(**r,first_error=(calls[0]-real[0])/MS,flips=len(exp),pred_flips=len(obs),matched=int(valid),
                switch_worst=max(abs(d)) if len(d) else None,step_mae=pair(real,z['executed'][z['fire']])['mae']),exp,obs


def one(job):
    inputs,prior,n,j,age,mode,out=job
    raw,b,i,est,clock=setup(inputs,n,j,age)
    z=engine.run(p.policy_closed.bare(raw),b['board'],b['lag'],i,clock,mode,est)
    segment=signed(n,j) if age else n
    key=dict(source=n,segment=segment,age=age,mode=mode)
    if mode=='fixed':
        if not age:
            np.testing.assert_array_equal(z['sim'],b['sim'])
            np.testing.assert_array_equal(z['mit'],b['sim_mit'][:-2])
        elif age==2000:
            with np.load(prior/'复验'/(segment+'_tuned.npz')) as f:
                np.testing.assert_array_equal(z['sim'],f['sim'])
                np.testing.assert_array_equal(z['mit'],f['sim_mit'])
    metrics,actual,model=clocks(raw,z)
    q=quality(raw,b,i,z)
    results=[];ax=[]
    for horizon,(a,end) in windows(b,i,j).items():
        scores,axis=score(q,a,end)
        fields=dict(**key,horizon=horizon,first_ns=z['board'][a],last_ns=z['board'][end-1])
        results.append(dict(**fields,**scores))
        for joint,e,l in zip(raw['joint_names'],axis,p.LIMIT,strict=True):
            ax.append(dict(**fields,joint=joint,error=e,limit=l,ok=int(e<=l)))
    path=out/f'{segment}_{age}_{mode}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**z,actual_switch=actual,expected_switch=model,axis_names=b['axis_names'],order=b['order'])
    info=dict(**key,offset_ns=clock[0],early=int(clock[1]),chosen_ns=z['delta_ns'],fired=int(z['first']),
        pending_ticks=z['pending'],**metrics,file=path.name,sha256=sha(path))
    return results,ax,info


def code():
    return {k:sha(Path(__file__).with_name(k+'.py')) for k in ('timing','engine','assess')}


def run(inputs,prior,folder,dev):
    if dev:
        folder.mkdir()
        write(folder/'design.json',dict(train=p.TRAIN,review=p.TEST,code=code(),modes=MODES,
              ages=[1000,2000,3000],prior=sha(prior/'SHA256SUMS'),plan=sha(engine.SCRATCH/'plan.md')))
    else:
        frozen=load(folder/'frozen.json')
        require(frozen['code']==code() and all(sha(folder/f)==v for f,v in frozen['sources'].items()),'not frozen')
    out=folder/('开发' if dev else '复验')
    out.mkdir()
    cases=[]
    rig=[]
    for n in p.TRAIN if dev else p.TEST:
        raw,b=source(inputs,n)
        rig.append(dict(source=n,start=int(b['board'][0]),end=int(b['board'][-1]),proof=b['proof']))
        cases.extend((inputs,prior,n,0,0,m,out) for m in MODES)
        cases.extend((inputs,prior,n,j,age,m,out) for j in range(len(b['edges']))
                        for age in [1000,2000,3000] for m in ('fixed','both'))
    write(out/'sources.json',rig)
    with ProcessPoolExecutor(max_workers=6) as pool:rows=list(pool.map(one,cases))
    csv_out(out/'误差.csv',[r for a in rows for r in a[0]])
    csv_out(out/'逐轴.csv',[r for a in rows for r in a[1]])
    csv_out(out/'时钟.csv',[a[2] for a in rows])
    print('traces',len(cases),'metrics',sum(len(a[0]) for a in rows))
    if dev:
        write(folder/'frozen.json',dict(code=code(),sources={str(f.relative_to(folder)):sha(f)
             for f in [folder/'design.json',*sorted(out.glob('*'))]},primary='both'))


if __name__=='__main__':
    *inputs,prior,folder,mode=sys.argv[1:]
    require(mode in ('train','review'),'operation')
    run(tuple(map(Path,inputs)),Path(prior),Path(folder),mode=='train')
