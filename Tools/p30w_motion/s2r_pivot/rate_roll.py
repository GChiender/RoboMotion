"""An isolated observation-gain experiment on continuous SR9 dynamics. No robot IO."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_prefix import chain,run,turns,score
from s2r_prefix.run import DEV,CHECK,base,MS,require,load,sha,prior,phase
from s2r_contact import policy_closed
from s2r_rgb.inputs import write
from . import rate_fit

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_pivot/rate'
LOCKS={'连续/回执.json':'6ec66292b7a1ac3797eef4672d20d4fdfb294bcfd6131ad5293f5115f1148d0a',
       '试验/开发.json':'7d475ee68d60fe58bec1e7edb0f14888c399e9aaf213b14659a2deb1c2742544',
       '试验/复核.json':'4a03635208bb5021db4d57a0353247a1f2e39e4f6c6b01a638237a5461168599'}

def pins():
    files=[Path(m.__file__) for m in (run,base,rate_fit,turns,chain,phase,prior,policy_closed)]
    files.extend([Path(__file__),HERE/'plan.md'])
    return {p.name:sha(p) for p in files}

def reference(key,branch):
    ref='连续/回执.json' if key=='D' else '试验/'+('复核' if key=='D1' else '开发')+'.json'
    pin=run.HERE/ref
    require(sha(pin)==LOCKS[ref],'receipt')
    path=pin.parent/((branch if key=='D' else key+'_'+branch)+'.npz')
    require(sha(path)==load(pin)['hashes' if key=='D' else 'sha'][branch if key=='D' else path.name],'prior')
    return path

def starting(key,raw,args):
    with patch.object(run.past,'HERE',HERE):
        return run.inputs('D1' if key=='D' else key,raw,args)

def get_cuts(key,raw,grid):
    t=raw['cmd_t']
    ix=np.flatnonzero((t>=grid[0])&(t<=grid[-1])&np.diff(raw['cmd'][:,2]!=0,prepend=False))
    keys=CHECK if key=='D' else [key]
    cuts=[]
    for prefix in keys:
        cuts+=list(base.labels(raw,prefix).items())
    points=[]
    for (event,hold),(a,b) in zip(cuts,t[ix].reshape(-1,2),strict=True):
        require(hold+400*MS<grid[-1],'late mode')
        points.append((event,int(a),int(b),int(hold)))
    require(all(x[-1]+400*MS<y[1] for x,y in zip(points,points[1:])),'overlap')
    return points

def rates(raw,z,a,b):
    t=raw['raw_imu_send_ns']
    begin=t.searchsorted(a)-1
    end=t.searchsorted(b)+1
    require(0<=begin and end<=len(t),'coverage')
    sl=slice(begin,end)
    it=t[sl]
    imu=raw['raw_imu'][sl]
    require(max(np.diff(it))<=10*MS,'imu gap')
    bounds=np.array([a,b],dtype=np.int64)
    real=float(turns.angles(it,imu[:,6:10],bounds)[0])
    integrated=float(turns.integrate(it,turns.rate(imu),bounds)[0])
    sim=float(turns.angles(z['t'],z['x'][:,[4,5,6,3]],bounds)[0])
    factor=float(np.pi/180*1e9/(b-a))
    return dict(measured_deg=real,gyro_deg=integrated,sim_deg=sim,error_deg=sim-real,
                real_rate=factor*real,sim_rate=factor*sim,bias=factor*(sim-real))

def name(key,branch,mode):
    return key+'_'+branch+'_'+mode+'.npz'

def simulate(task):
    dest,key,branch,mode,gain,args,seed=task
    original=phase.independent
    obs=[]
    def setup(*values):
        r=original(*values)
        run.install(r,seed,branch)
        old=r.shaped
        r.shaped=rate_fit.scale(old,gain)
        r.filtered=r.shaped[:,2]
        walk,fire=policy_closed.cycle(r.shaped)
        np.testing.assert_array_equal(walk,r.walking)
        np.testing.assert_array_equal(fire,r.fire)
        obs.append((r,old))
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',setup):
        z=base.integrate(**args,slot=0,ordinal=0)
    (r,old),=obs
    z.update(shaped=old,view=r.shaped,index=np.flatnonzero(r.fire),walk=r.walking,delay=r.delay)
    ref=reference(key,branch)
    changed=np.flatnonzero(old[:,2]!=r.shaped[:,2])
    if key in DEV or mode=='base':require(not len(changed),'low-rate response changed')
    if mode=='fit' and key.startswith('D'):require(len(changed)>0,'inactive')
    with np.load(ref) as src:
        for field in ('t','tick','axes','shaped','index','walk','delay','switch'):
            np.testing.assert_array_equal(z[field],src[field])
        for field,ts in [('x','t'),('mit','tick'),('loads_N','t'),('vxy','t')]:
            keep=z[ts]<z['tick'][changed[0]] if len(changed) else np.ones(len(z[ts]),bool)
            np.testing.assert_array_equal(z[field][keep],src[field][keep])
    if key=='D' and branch=='full':
        with np.load(dest/name('D1',branch,mode)) as first:
            for field in ['t','x','tick','mit','vxy','view','shaped','loads_N','walk','switch']:
                np.testing.assert_array_equal(first[field],z[field][:len(first[field])])
    f=dest/name(key,branch,mode)
    with f.open('xb') as io:np.savez_compressed(io,**z)
    row=dict(series=key,branch=branch,mode=mode,gain=gain,
             source=f.name,digest=sha(f),reference=sha(ref),frames=len(z['t']),
             changed=len(changed),aborted=int(key in DEV),simulated=1,device=0)
    print(f.name,len(changed),row['digest'][:10],flush=True)
    return row

def generate(out):
    out.mkdir()
    cfg=dict(code=pins(),model=prior.HASHES,source=LOCKS,method='origin_lsq',
             d1_only=True,range=rate_fit.RANGE,weight_steps=[.3,1.1],margin_ms=1500,
             activation='simulation_observation',clock_us=500,device=False,authorized=False)
    write(out/'方案.json',cfg)
    key,raw,args,_=next(base.read(CHECK))
    require(key=='D1','development order')
    p=starting(key,raw,args)
    rows=[simulate((out,key,'full','base',1.,args,p))]
    cuts=get_cuts(key,raw,args['t'])
    fit=[]
    with np.load(out/rows[0]['source']) as data:
        z=dict(data)
        for event,on,off,hold in cuts:
            _,a,b=rate_fit.windows(on,off,hold)[1]
            plateau=z['shaped'][(z['tick']>=a)&(z['tick']<b),2]
            require(np.min(np.abs(plateau))>=1.1 and np.ptp(plateau)<.1,'nonsteady D1')
            fit.append(dict(event=event,begin_ns=a,end_ns=b,min_cmd=float(plateau.min()),
                         max_cmd=float(plateau.max()),**rates(raw,z,a,b)))
    gain=rate_fit.coefficient(fit)
    write(out/'冻结.json',dict(plan=sha(out/'方案.json'),training=rows[0],observations=fit,gain=gain))
    frozen=sha(out/'冻结.json')
    print('coefficient',gain,flush=True)
    rows.append(simulate((out,key,'full','fit',gain,args,p)))
    # Only now read and evaluate the second windows/slow cases.
    raw,args,_,_=chain.setup()
    tasks=[(out,'D',branch,mode,k,args,p) for branch in ('full','sr9') for mode,k in [('base',1.),('fit',gain)]]
    for key,raw,args,_ in base.read(DEV):
        seed=starting(key,raw,args)
        tasks.extend((out,key,'full',mode,k,args,seed) for mode,k in [('base',1.),('fit',gain)])
    with ProcessPoolExecutor(max_workers=4) as workers:rows.extend(workers.map(simulate,tasks))
    require(len(rows)==14 and sha(out/'冻结.json')==frozen and pins()==cfg['code'],'configuration drift')
    for k in DEV:
        require(sha(out/name(k,'full','base'))==sha(out/name(k,'full','fit')),'slow replay changed')
    write(out/'回执.json',dict(trajectories=rows,freeze=frozen))
if __name__=='__main__':generate(Path(sys.argv[1]))
