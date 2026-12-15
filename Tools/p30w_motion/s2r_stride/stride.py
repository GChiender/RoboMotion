"""Stand before the displacement, drive with actual SE2 including x and y, and compare at original ticks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_pivot import free,contact
from s2r_pivot.free import MS,DEV,CHECK,phase,base,prior,require,sha
from s2r_response import echo,clocks
from s2r_transfer.gravity import rotate
from s2r_rgb.contact_static import plane,up,fit_rot,Geometry,unit
from s2r_sweep.clock_review import table
from s2r_sweep.clock_math import jumps
from s2r_contact import policy_forecast as pf
from . import windows as W
from .context import HERE,load,write

LEADS=(0,1710,1750,1790)
GRID=[(m,h) for h in ('plain','period') for m in ('none','common','roll','pitch','local','half','reverse')]
RATE=20*MS
def reference(key,raw,a):
    boundary=int(a['t'][0])-(1790*MS if key=='D12' else 0)
    j=W.before(raw['send_ns'],boundary,300,4)
    i=W.before(raw['raw_imu_send_ns'],boundary,300,10)
    c=W.before(raw['cmd_t'],boundary,300,52)
    v=abs(raw['dq'][j]).max()
    im=raw['raw_imu'][i]
    w=np.linalg.norm(im[:,3:6],axis=1).max()
    cmd=abs(raw['cmd'][c]).max()
    g=np.linalg.norm(im[:,:3].mean(0))
    require(W.quiet(v,w,cmd,g),'not stationary '+key)
    r=phase.independent(a['cmd'],a['t'],base.old.LAG,a['params'])
    geo=Geometry(r.world.model)
    n,err=plane(*geo(np.median(raw['q'][j],axis=0)))
    d=unit(up(im[:,6:10]).mean(0))
    R,x,y=fit_rot(d,n)
    np.testing.assert_allclose(R,W.matrix(x,y),atol=1.e-12)
    np.testing.assert_allclose(R@d,n,atol=1.e-12)
    return dict(series=key,end_ns=boundary,joint_samples=len(raw['dq'][j]),imu_samples=len(im),
         speed=v,gyro=w,cmd=cmd,acc=g,roll=x,pitch=y,residual_mm=err*1000)

def seed_plan(key,raw,a,lead):
    start=int(a['t'][0])-lead*MS
    cmd=raw['cmd_t']
    js=raw['send_ns'];it=raw['raw_imu_send_ns'];tt=raw['raw_target_send_ns']
    # Uninterrupted feedback for evaluation, never delivered to simulation after start.
    s=W.before(tt,start,1200,4)
    require(not jumps(raw['raw_target'][s]),'prefix heartbeats')
    j=W.before(js,start,300,4);i=W.before(it,start,300,10);c=W.before(cmd,start,300,52)
    v=abs(raw['dq'][j]).max()
    im=raw['raw_imu'][i]
    w=np.linalg.norm(im[:,3:6],axis=1).max()
    req=abs(raw['cmd'][c]).max()
    g=np.linalg.norm(im[:,:3].mean(0))
    stable=W.quiet(v,w,req,g)
    require(stable or (key=='D12' and lead==0),'unstable')
    scores=clocks.choose(clocks.prefix(key,raw,start))
    future=echo.plan(key,raw,start)
    p=prior.inputs('D1' if key=='D12' else key,raw,dict(a,t=[start]))
    meta=dict(series=key,lead=lead,stable=int(stable),begin_ns=start,speed=v,gyro=w,request=req,acc=g,
              joint_age_ns=start-p['joint_ns'],imu_age_ns=start-p['imu_ns'],mit_age_ns=start-p['mit_ns'],
              prefix_hits=scores['hits'],prefix_n=scores['frames'],joint_back=scores['joint'],imu_back=scores['imu'],
              forecast_index=future['index'],next_packet=future['first'])
    return p,future,meta

def runner(cmd,t,lag,p):
    # The old world constructor is yaw-only. Use it for static reset, then replace
    # its entire request profile and firing schedule before the first dynamic step.
    blank=dict(cmd_board_ns=cmd['cmd_board_ns'],cmd=np.zeros_like(cmd['cmd']))
    r=phase.independent(blank,t,lag,p)
    prefix=r.ticks[0]+np.arange(-300,0)*10*MS
    r.shaped=pf.shape(cmd,np.r_[prefix,r.ticks],lag,'sync')[300:]
    r.walking,r.fire=W.cycle(r.shaped)
    r.filtered=r.shaped[:,2]
    require(not r.walking[0] and len(r.targets)==0 and not r.count,'reset')
    return r

def orientation(name,local,shared):
    x,y=local;a,b=shared
    return {'none':(0.,0.),'common':(a,b),'roll':(a,0.),'pitch':(0.,b),
            'local':(x,y),'half':(.5*x,.5*y),'reverse':(-x,-y)}[name]

def simulate(a,seed,plan,lead,h,angles):
    body=W.matrix(*angles)
    t=a['t']
    grid=W.grid(t,lead)
    r=runner(a['cmd'],grid,base.old.LAG,a['params'])
    p=dict(seed,imu0=seed['imu0'].copy())
    if np.any(angles):
        p['imu0'][6:10]=rotate(p['imu0'][None,6:10],body.T)[0]
        p['imu0'][3:6]=body@p['imu0'][3:6]
    prior.install(r,p,'full')
    if np.any(angles):
        call=r.actor.step
        def sample(w,g,q,v,cmd):
            return call(body.T@w,body.T@g,q,v,cmd)
        r.actor.step=sample
    used,saved,lookup=echo.configure(r,plan,'fixed',h)
    # Observe both parities of the 10 ms grid, without interpolating states.
    obs=[];velocity=[];support=[];slip=[]
    tick=0;step=free.mj.mj_step
    ids={g:i for i,g in enumerate(base.wheel_ids(r.world.model,a['names']))}
    def tap(m,d):
        nonlocal tick
        if not tick%20:
            obs.append(base.record(r))
            qv=d.qvel.copy()
            velocity.append(qv[:3])
        step(m,d)
        if not tick%20:
            load,sq=base.contacts(m,d,qv,ids)
            support.append(load)
            slip.append(sq)
        tick+=1
    with patch.object(free.mj,'mj_step',tap):
        for _ in grid:r.step(None)
    require(tick==len(grid)*40 and len(obs)==len(r.targets) and not saved and not lookup,'timeline')
    states=np.array(obs)
    clock=grid[0]+np.arange(len(obs))*10*MS
    x=W.in_sensor(states,body)
    ix=np.searchsorted(clock,t)
    np.testing.assert_array_equal(clock[ix],t)
    require(np.isfinite(states).all() and np.isfinite(r.targets).all(),'non-finite')
    j=int(ix[0])
    return dict(t=t,x=x[ix],tick=r.ticks[j:j+2*len(t)],mit=np.array(r.targets)[j:j+2*len(t)],
        axes=a['names'],body=states,frame=clock,rotation=body,all_mit=np.array(r.targets),
        vxyz=np.array(velocity),loads_N=np.array(support),slip_sq=np.array(slip),
        shaped=r.shaped,walk=r.walking,fire=r.fire,sample=np.array(used))

def run(job):
    out,key,a,p,plan,lead,trial,angles=job
    phase.WORK=base.policy_clock.WORK=HERE
    m,h=GRID[trial]
    z=simulate(a,p,plan,lead,h,angles)
    if m=='none' and not lead:
        src=echo.HERE/'周期'/f'{key}_fixed_{h}.npz'
        require(sha(src)==load(src.parent/'回执.json')['files'][src.name],'old trace')
        with np.load(src) as f:
            for k in ('x','mit','tick','t','axes','sample'):np.testing.assert_array_equal(z[k],f[k])
            np.testing.assert_array_equal(z['loads_N'][::2],f['loads_N'])
    dest=out/f'{key}_{lead}_{trial:02d}.npz'
    with dest.open('xb') as f:np.savez_compressed(f,**z)
    print(dest.name,sha(dest)[:9],flush=True)
    return dest.name,sha(dest)

def selection(rows):
    data=[]
    for i,(name,h) in enumerate(GRID):
        group=[row for row in rows if row['trial']==i]
        require([r['series'] for r in group]==list(DEV) and all(r['lead']==0 for r in group),'C only')
        data.append([np.mean([r[k] for r in group]) for k in contact.METRICS])
    rank=contact.losses(data)
    chosen=min((i for i,(m,h) in enumerate(GRID) if m!='reverse'),key=rank.__getitem__)
    return chosen,[dict(trial=i,model=m,observe=h,chosen=int(i==chosen),loss=rank[i],
          **dict(zip(contact.METRICS,row))) for i,((m,h),row) in enumerate(zip(GRID,data))]

def group(dest,keys,n,shared=None):
    phase.WORK=base.policy_clock.WORK=HERE
    items=list(free.source(keys))
    static=[reference(k,raw,a) for k,raw,a,_ in items]
    if keys==DEV:shared=np.median([[s['roll'],s['pitch']] for s in static],axis=0).tolist()
    require(shared is not None,'fixed C reference')
    jobs=[];records=[]
    for (key,raw,a,ev),g in zip(items,static,strict=True):
        for lead in (LEADS if keys==CHECK else [0]):
            p,future,meta=seed_plan(key,raw,a,lead)
            require(meta['begin_ns']>=g['end_ns'],'future sample')
            records.append(meta)
            for i,(m,h) in enumerate(GRID):
                ang=orientation(m,(g['roll'],g['pitch']),shared)
                jobs.append((dest,key,a,p,future,lead,i,ang))
    with ProcessPoolExecutor(n) as pool:hashes=dict(pool.map(run,jobs))
    return static,records,shared,hashes

def pins():
    return {p.name:sha(p) for p in [HERE/'plan.md',Path(__file__),
        *[Path(o.__file__) for o in (W,prior,base,pf,echo,clocks,phase,free,contact)]]}

def execute(out,n):
    from .compare import measure
    out.mkdir()
    write(out/'设计.json',dict(inputs=pins(),grid=GRID,ref=free.REF,device=False,lead=LEADS))
    a,b,mean,h1=group(out,DEV,n)
    rows=measure(out,DEV,h1)[0]
    pick,scores=selection(rows)
    table(out,'选择',scores)
    write(out/'冻结.json',dict(development=h1,choice=pick,common_deg=mean,
          plan=sha(out/'设计.json'),scores=sha(out/'选择.csv')))
    digest=sha(out/'冻结.json')
    c,d,_,h2=group(out,CHECK,n,mean)
    require(sha(out/'冻结.json')==digest,'freeze')
    table(out,'静立',a+c)
    table(out,'起点',b+d)
    write(out/'回执.json',dict(files={**h1,**h2},frozen=digest,stance=sha(out/'静立.csv'),leads=sha(out/'起点.csv')))
if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]))
