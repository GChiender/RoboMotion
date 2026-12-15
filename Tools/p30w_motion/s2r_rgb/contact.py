"""Offline wheel support inference."""
import numpy as np

LEGS=('FL','RL','FR','RR')
NAMES=[a+'_'+b+'_joint' for a in LEGS for b in ('hip','thigh','calf','foot')]
RADIUS=.108
HALF=.0225
PERIOD_NS=2_000_000
FORCE=35.
SENSITIVITY=(15.,35.,70.)


def prior(t,query,max_ns):
    query=np.asarray(query)
    if np.any(np.diff(t)<=0) or np.any(np.diff(query)<=0):raise ValueError('order')
    i=t.searchsorted(query,side='right')-1
    if (np.any(i<0) or np.any(query-t[i]>max_ns)
            or np.any(np.diff(t[i[0]:i[-1]+2])>max_ns)):raise ValueError('gap')
    return i


def relative(z,axis_z):
    extension=RADIUS*np.sqrt(np.maximum(0.,1.-axis_z**2))+HALF*abs(axis_z)
    h=z-extension
    return h-np.min(h,axis=-1,keepdims=True)


def torque(q,v,command):
    p,d,ff,kp,kd,cap=np.moveaxis(command,-1,0)
    return np.clip(ff+kp*(p-q)+kd*(d-v),-cap,cap)


def balance(j,effort,bias):
    # Explicit right-side column works with both numpy 1.26 and 2.x.
    try:
        return np.linalg.solve(np.swapaxes(j,-1,-2),(bias-effort)[...,None])[...,2,0]
    except np.linalg.LinAlgError:
        raise ValueError('singular leg') from None


def metrics(truth,estimate):
    y,x=np.asarray(truth,bool),np.asarray(estimate,bool)
    if x.shape!=y.shape:raise ValueError('shape mismatch')
    tp,tn,fp,fn=[int(m.sum()) for m in (x&y,~x&~y,x&~y,~x&y)]
    recall=tp/(tp+fn) if tp+fn else None
    spec=tn/(tn+fp) if tn+fp else None
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,recall=recall,specificity=spec,
            ba=.5*(recall+spec) if None not in (recall,spec) else None,
            precision=tp/(tp+fp) if tp+fp else None)


def phase(t,a,b):
    t=t-t[0]
    x=np.column_stack([a,b]).astype(float)
    x-=x.mean(axis=0)
    if np.min(x.std(axis=0))<1e-5:return None
    if len(x)<3000 or not np.allclose(np.diff(t),.002):raise ValueError('clock')
    freq=np.fft.rfftfreq(131072,.002)
    bins=(freq>=1.)&(freq<=4.)
    spec=np.abs(np.fft.rfft(x*np.hanning(len(t))[:,None],131072,axis=0))[bins]
    fa,fb=freq[bins][spec.argmax(0)]
    coeff=[]
    for center in np.arange(1.,t[-1]-1.,.5):
        w=(1.+np.cos(np.pi*np.clip(t-center,-1.,1.)))/2.
        y=x-np.average(x,axis=0,weights=w)
        z=(w*np.exp(-2j*np.pi*fa*t))@y
        # Reject low-energy or nonperiodic windows before computing relative phase.
        amp=np.abs(z)*2./w.sum()
        dev=np.sqrt(np.average(y*y,axis=0,weights=w))
        if np.min(amp)<1e-6 or np.min(amp/np.maximum(dev,1e-9))<.25:return None
        coeff.append(np.angle(z[1]*np.conj(z[0])))
    ph=np.degrees(np.unwrap(coeff))
    return dict(hz_a=float(fa),hz_b=float(fb),span_s=.5*(len(ph)-1),
                advance_deg=float(ph[-1]-ph[0]),phase_deg=ph.tolist())


def ids(m):
    import mujoco as mj
    wheels=[m.geom(c+'_foot_0') for c in LEGS]
    if any(g.type[0]!=mj.mjtGeom.mjGEOM_CYLINDER or tuple(g.size[:2])!=(RADIUS,HALF)
              for g in wheels):raise ValueError('wheel geometry')
    return {g.id:i for i,g in enumerate(wheels)}


def normals(m,d,lookup=None):
    import mujoco as mj
    if lookup is None:lookup=ids(m)
    f=np.empty(6)
    total=np.zeros(4)
    for k in range(d.ncon):
        a,b=d.contact[k].geom
        if min(a,b)!=0:continue
        j=lookup.get(max(a,b))
        if j is None:raise ValueError('other floor contact')
        mj.mj_contactForce(m,d,k,f)
        total[j]+=f[0]
    return total


def sample_policy(w,commands,expected):
    # Same torque law and 40 substeps as World.step with 0.5 ms contact-force taps.
    import mujoco as mj
    from s2r.native import record
    m,d=w.model,w.data
    lookup=ids(m)
    order=[list(w.actor.driver.walk.names).index(n) for n in NAMES]
    if (m.opt.timestep!=.0005 or w.period!=40 or m.geom(0).name!='floor'
          or list(w.delay)!=[8]*4+[0]*12):raise ValueError('unexpected timing')
    n=10*len(commands)
    arrays={k:np.empty((n,p)) for k,p in [('q',16),('v',16),('effort',16),
                                       ('omega',3),('attitude',4),('force',4)]}
    arrays['mit']=np.empty((n,16,6))
    bootstrap=normals(m,d,lookup)
    for idx,yaw in enumerate(commands):
        np.testing.assert_allclose(record(w),expected[idx],rtol=0,atol=1e-10)
        mit=w.actor.step(d.qvel[3:6],w.gravity(),d.qpos[w.qi],d.qvel[w.vi],[0.,0.,yaw])
        delayed=np.where(w.delay[:,None]>0,w.previous,mit)
        for k in range(40):
            active=delayed if k<8 else mit
            if k%4==0:
                i=idx*10+k//4
                arrays['attitude'][i]=d.qpos[3:7]
                arrays['omega'][i]=d.qvel[3:6]
                arrays['q'][i]=d.qpos[w.qi][order]
                arrays['v'][i]=d.qvel[w.vi][order]
                arrays['mit'][i]=(w.previous if k==0 else mit)[order]
                arrays['force'][i]=bootstrap
                arrays['effort'][i]=d.qfrc_actuator[w.vi][order]
                bootstrap=np.zeros(4)
            q,dq,ff,kp,kd,cap=active.T
            cap=np.minimum(cap,w.limit)
            tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
            d.ctrl[w.ai]=np.clip(tau,-cap,cap)
            mj.mj_step(m,d)
            bootstrap+=normals(m,d,lookup)/4
        w.previous=mit
        w.steps+=1
    if any(v.number for v in d.warning) or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('invalid simulation')
    return arrays


def geometry(m,signals):
    # No base height/translation, contact, externally observed support, or previous model truth here.
    import mujoco as mj
    x=signals
    d=mj.MjData(m)
    ns=len(x['q'])
    gears=np.array(list(ids(m)))
    jids=[m.joint(name).id for name in NAMES]
    qi=m.jnt_qposadr[jids]
    vi=m.jnt_dofadr[jids]
    vid=vi.reshape(4,4)[:,:3]
    jacobian=np.zeros((ns,4,3,3))
    bias=np.empty((ns,4,3))
    bottom=np.empty((ns,4))
    j=np.zeros((3,m.nv))
    norm=np.linalg.norm(x['attitude'],axis=1)
    if not np.all(abs(norm-1)<.02):raise ValueError('IMU norm')
    for r in range(ns):
        d.qpos[:3]=[0.,0.,1.5]
        d.qpos[3:7]=x['attitude'][r]/norm[r]
        d.qvel[3:6]=x['omega'][r]
        d.qpos[qi]=x['q'][r]
        d.qvel[vi]=x['v'][r]
        mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        if any(0 in c.geom for c in d.contact):raise ValueError('floor must stay out of reach')
        bias[r]=d.qfrc_bias[vid]-d.qfrc_passive[vid]
        axes=d.geom_xmat[gears][:,[2,5,8]]
        centres=d.geom_xpos[gears]
        az=axes[:,2]
        bottom[r]=relative(centres[:,2],az)
        # Approximate force acts through the tread midline, avoiding a discrete edge flip.
        radial=np.array([0.,0.,1.])-axes*az[:,None]
        points=centres-RADIUS*radial/np.linalg.norm(radial,axis=1)[:,None]
        for i,g in enumerate(gears):
            mj.mj_jac(m,d,j,None,points[i],m.geom_bodyid[g])
            jacobian[r,i]=j[:,vid[i]]
    effort=x['effort'].reshape(-1,4,4)[:,:,:3]
    estimate=torque(x['q'],x['v'],x['mit']).reshape(-1,4,4)[:,:,:3]
    if not np.isfinite(jacobian).all() or np.max(np.linalg.cond(jacobian))>100:
        raise ValueError('ill-conditioned geometry')
    return dict(gap=bottom,balance=balance(jacobian,effort,bias),command=balance(jacobian,estimate,bias))

FIELDS=('gap','balance','command')


def combine(arrays,thresholds):
    binary={k:(arrays[k]<=thresholds[k] if k=='gap' else arrays[k]>=thresholds[k]) for k in FIELDS}
    votes=sum(v.astype(int) for v in binary.values())
    binary['agreement']=np.where(votes==3,1,np.where(votes==0,0,-1))
    return binary


def select(name,values,truth):
    grid=[.0001,.0005,.001,.002,.004,.008,.012,.016,.020,.030] if name=='gap' else list(range(10,151,5))
    trials=[]
    for threshold in grid:
        result=metrics(truth,values<=threshold if name=='gap' else values>=threshold)
        if result['ba'] is None:raise ValueError('missing support class')
        trials.append(dict(threshold=threshold,**result))
    return dict(best=max(trials,key=lambda s:s['ba'])['threshold'],trials=trials)


def windows(t,edges):
    return {k:(t>=a+1_000_000_000)&(t<b-1_000_000_000)
            for k,(a,b) in zip(('CCW','CW'),edges,strict=True)}


def observed(raw,t):
    if list(raw['joint_names'])!=NAMES or list(raw['state_fields'][:3])!=['position','velocity','effort']:
        raise ValueError('wrong joints')
    if (list(raw['target_fields'][:6])!=['position','velocity','effort','stiffness','damping','max_effort']
            or list(raw['imu_fields'][3:])!=['wx','wy','wz','qx','qy','qz','qw']):
        raise ValueError('incorrect channels')
    i=prior(raw['state_board_ns'],t,4_000_000)
    j=prior(raw['imu_board_ns'],t,10_000_000)
    k=prior(raw['target_board_ns'],t,4_000_000)
    s=raw['state'][i]
    if np.any(s[:,:,5]!=4096) or np.any(s[:,:,6]!=0):raise ValueError('motor not ready')
    imu=raw['imu'][j]
    return dict(q=s[:,:,0],v=s[:,:,1],effort=s[:,:,2],mit=raw['target'][k,:,:6],
                omega=imu[:,3:6],attitude=imu[:,[9,6,7,8]],
                state_age_ns=t-raw['state_board_ns'][i],imu_age_ns=t-raw['imu_board_ns'][j],
                mit_age_ns=t-raw['target_board_ns'][k])


def replay(raw,base,split):
    from s2r.native import world,drive_filter
    from s2r.identify import group
    source=group(raw,int(split=='second'))
    path=base/(split+'_1.300_0.20.npz')
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['board'],source['board'])
        w=world()
        if w.robot.sources['urdf_sha256']!='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6':
            raise ValueError('source model')
        simulated=sample_policy(w,drive_filter(source['command'],1.3,.2),saved['sim'])
    t=source['board'].repeat(10)+np.tile(np.arange(10)*PERIOD_NS,len(source['board']))
    if np.any(np.diff(t)!=PERIOD_NS):raise ValueError('sampling interval')
    simulated.update(geometry(w.model,simulated))
    edges=source['edges']
    for (a,b),sign in zip(edges,[1,-1],strict=True):
        if np.median(source['command'][(source['board']>=a)&(source['board']<b)])*sign<=0:
            raise ValueError('direction')
    return w,t,edges,simulated


def validation(sim,mask):
    estimates=sim['predictions']
    rows={}
    for cutoff in SENSITIVITY:
        truth=sim['force'][mask]>=cutoff
        result={}
        for method,value in estimates.items():
            calls=value[mask]
            stats=[]
            for i in [0,1,2,3,None]:
                x=truth if i is None else truth[:,i]
                y=calls if i is None else calls[:,i]
                valid=y!=-1
                stats.append(dict(coverage=float(valid.mean()),**metrics(x[valid],y[valid])))
            result[method]=dict(zip((*LEGS,'all'),stats))
        rows[str(int(cutoff))]=result
    return rows


def contrast(sim,real,t,mask):
    ts=(t[mask]-t[mask][0])*1e-9
    details={}
    for i,leg in enumerate(LEGS):
        force=sim['force'][mask,i]
        r=dict(sim_support=float((force>=FORCE).mean()))
        for name,x in [('sim',sim),('real',real)]:
            q=x['predictions']
            vote=q['agreement'][mask,i]
            r[name+'_voted']=dict(load=float((vote==1).mean()),unload=float((vote==0).mean()),
                unknown=float((vote==-1).mean()))
            r[name+'_effort_vs_command_disagree']=float((q['balance'][mask,i]!=q['command'][mask,i]).mean())
            r[name+'_gap_vs_effort_disagree']=float((q['balance'][mask,i]!=q['gap'][mask,i]).mean())
        for k in FIELDS:
            a,b=(s['predictions'][k][mask,i] for s in (real,sim))
            r[k]=dict(real=float(a.mean()),sim=float(b.mean()),disagreement=float((a!=b).mean()),
                     analog_phase=phase(ts,real[k][mask,i],sim[k][mask,i]),
                     binary_phase=phase(ts,a,b),simulation_phase_check=phase(ts,force,sim[k][mask,i]))
        r['velocity_phase']=phase(ts,real['v'][mask,4*i+3],sim['v'][mask,4*i+3])
        r['effort_phase']=phase(ts,real['effort'][mask,4*i+2],sim['effort'][mask,4*i+2])
        r['load_vs_speed']={side:phase(ts,x['balance'][mask,i],x['v'][mask,4*i+3]) for side,x in [('real',real),('sim',sim)]}
        details[leg]=r
    return details


def run(path,base,out):
    from pathlib import Path
    from s2r.identify import SHA,write
    import json,hashlib,mujoco as mj
    def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    if digest(path)!=SHA:raise ValueError('source digest')
    raw=dict(np.load(path,allow_pickle=False))
    out.mkdir(parents=True)
    source=Path(__file__)
    write(out/'plan.json',dict(script=digest(source),input_sha256=SHA,simulation=mj.__version__,numpy=np.__version__,
            fit='first_simulation_only',primary_normal_N=FORCE,secondary_normal_N=SENSITIVITY,
            primary_proxy='balance',grid_ns=PERIOD_NS,screen_each_wheel_ba=.85,order=NAMES))
    model=out/'frozen.json'
    data={}
    for split in ['first','second']:
        w,t,edges,sim=replay(raw,base,split)
        if split=='first':
            end=t[-1]
            score={k:select(k,sim[k],sim['force']>=FORCE) for k in FIELDS}
            selected={k:s['best'] for k,s in score.items()}
            write(model,dict(plan=digest(out/'plan.json'),archive=digest(base/'first_1.300_0.20.npz'),
                        robot=w.robot.sources['urdf_sha256'],compiled=w.robot.sources['generated_mjcf_sha256'],
                        last_ns=int(end),scores=score,thresholds=selected))
            frozen=digest(model)
            print('selected',selected,'frozen',frozen,flush=True)
        elif t[0]<=end:raise ValueError('overlap')
        if digest(model)!=frozen:raise ValueError('freeze changed')
        conf=json.loads(model.read_text())['thresholds']
        sim['predictions']=combine(sim,conf)
        m=windows(t,edges)
        val={label:validation(sim,subset) for label,subset in dict(whole=t>t[0],**m).items()}
        real=observed(raw,t)
        real.update(geometry(w.model,real))
        real['predictions']=combine(real,conf)
        comparisons={label:contrast(sim,real,t,subset) for label,subset in m.items()}
        packed=dict(board_ns=t,axes=NAMES,legs=LEGS,edges=edges)
        for label,x in [('real',real),('sim',sim)]:
            packed.update({label+'_'+k:v for k,v in x.items() if k!='predictions'})
            packed.update({label+'_flag_'+k:v for k,v in x['predictions'].items()})
        artifact=out/(split+'.npz')
        with artifact.open('xb') as f:np.savez_compressed(f,**packed)
        with np.load(artifact,allow_pickle=False) as z:
            for key in z:np.testing.assert_array_equal(z[key],packed[key])
        ages={k:np.quantile(v,[0,.5,1]).tolist() for k,v in real.items() if k.endswith('_age_ns')}
        data[split]=dict(samples=len(t),validation=val,comparison=comparisons,ages_ns=ages,
                    sha256=digest(artifact),archive=digest(base/(split+'_1.300_0.20.npz')))
        print(split,len(t),{k:round(v['all']['ba'],4) for k,v in val['whole']['35'].items()},flush=True)
        for side,v in comparisons.items():
            print(side)
            for leg,r in v.items():
                print(leg,'loaded',round(r['sim_support'],3),round(r['balance']['real'],3),
                      'unknown',round(r['real_voted']['unknown'],3),
                      'Δphase',[(p and round(p['advance_deg'],1)) for p in
                      [r[k]['analog_phase'] for k in FIELDS]+[r['velocity_phase'],r['effort_phase']]],flush=True)
    write(out/'results.json',dict(frozen_sha256=frozen,independent=False,**data))


if __name__=='__main__':
    from pathlib import Path
    import sys
    run(*map(Path,sys.argv[1:]))
