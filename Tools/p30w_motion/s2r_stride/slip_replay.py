"""Compare the same rigid-wheel constraint on hardware observations and archived MuJoCo states."""
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
from s2r_pivot import free
from s2r_pivot.free import phase,base,require,DEV,CHECK,sha
from s2r_response import context as old
from s2r_passage import ground_raw
from s2r_coast import load_contact as geom
from s2r_sweep.clock_review import table
from . import slip,slip_stagger

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_stride/slip'
EXPECTED={'CL2':'d80d03da90af90713b78c9d516ac3c5ea2c696f0f6bbcc1fbf22e68753ca0c69',
          'CL3':'ee537745d8767a59eb868c27b414f1d1dabe7fa801b012b9178333b537112c41',
          'CR1':'631818a7d1e629507fd894af1d009792fce6aee3f98fbda72b8a961dad86069c',
          'CR2':'6a37f6cbe6e217801b483d6ac00b1dc5ed1835a61e695ec4421e2b63043360c2',
          'D12':'26dcf4394040d326f741c5581d55bc0fb26e4f1c402fe26dc454ff6e554c990f'}
FEET=['FL','FR','RL','RR']


def states(raw,z):
    t=z['t']
    j=slip.stamp(raw,t,'send_ns',4)
    i=slip.stamp(raw,t,'raw_imu_send_ns',10)
    k=slip.stamp(raw,t,'raw_target_send_ns',4)
    order=[list(raw['joint_names']).index(n) for n in z['axes']]
    require(sorted(order)==list(range(16)) and j[0]>0 and (np.diff(t)==20_000_000).all(),'grid')
    kd=raw['raw_target'][k][:,order[-4:],4]
    require((kd==kd[:,:1]).all() and np.isin(kd,[3,5]).all(),'modes')
    q,dq=raw['q'][j][:,order],raw['dq'][j][:,order]
    repeated=np.logical_and.reduce([np.all((raw[f][j]==raw[f][j-1])[:,order[:12]],axis=1) for f in ('q','dq')])
    imu=raw['raw_imu'][i]
    quat=imu[:,[9,6,7,8]]
    n=np.linalg.norm(quat,axis=1)
    require(np.max(np.abs(n-1))<.01,'quaternion')
    x=np.c_[np.zeros((len(t),3)),quat/n[:,None],imu[:,3:6],q,dq]
    ages=np.array([(t-raw[stream][ix])/1e6 for stream,ix in
                   [('send_ns',j),('raw_imu_send_ns',i),('raw_target_send_ns',k)]]).T
    return x,kd[:,0]==3,repeated,ages


def kinematics(world,names,x,matrices=None):
    """Predict base velocity making a selected tread point stationary in the world XY plane."""
    m=world.model
    d=mj.MjData(m)
    ids=geom.wheel_ids(m,names)
    require(list(n[:2] for n in names[-4:])==FEET and np.allclose(m.geom_size[ids,:2],[.108,.0225]),'wheel geometry')
    require(x.shape==(len(x),42) and np.isfinite(x).all(),'state')
    z=np.empty((len(x),4))
    variants={k:np.empty((len(x),4,2)) for k in ('edge','centre','no_leg','no_gyro','wheel')}
    worst=0.
    body=np.empty(6)
    for frame,row in enumerate(x):
        d.qpos[:7]=row[:7]
        d.qpos[world.qi]=row[10:26]
        d.qvel[3:6]=row[7:10]
        d.qvel[world.vi]=row[26:42]
        mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        mid,edge=geom.points(m,d,ids)
        level=d.geom_xmat[ids,8]==0
        edge[level]-=m.geom_size[ids[level],1:2]*d.geom_xmat[ids[level]][:,[2,5,8]]
        z[frame]=edge[:,2]
        jac=geom.jac(m,d,ids,edge)[:,:2]
        if matrices is not None:
            matrices[frame,0]=-geom.jac(m,d,ids,mid)[:,:2][:,:,world.vi]
            matrices[frame,1]=-jac[:,:,world.vi]
        point=jac@d.qvel
        variants['edge'][frame]=-point
        variants['centre'][frame]=-geom.jac(m,d,ids,mid)[:,:2]@d.qvel
        variants['no_leg'][frame]=-point+jac[:,:,world.vi[:12]]@row[26:38]
        variants['no_gyro'][frame]=-point+jac[:,:,3:6]@row[7:10]
        variants['wheel'][frame]=-jac[:,:,world.vi[-4:]]@row[38:42]
        # Independent object velocity and rigid point formula, no Jacobian in this check.
        if frame%17==0:
            for leg,g in enumerate(ids):
                mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,g,body,0)
                velocity=body[3:]+np.cross(body[:3],edge[leg]-d.geom_xpos[g])
                worst=max(worst,float(np.max(np.abs(point[leg]-velocity[:2]))))
    require(worst<1e-10 and np.isfinite(z).all(),'rigid point identity')
    return z,variants,worst


def trajectories():
    phase.WORK=base.policy_clock.WORK=HERE
    for group in (DEV,CHECK):
        for key,raw,args,_ in free.source(group):
            src=old.HERE/'整段'/f'{key}_00.npz'
            require(sha(src)==EXPECTED[key],'baseline hash')
            with np.load(src,allow_pickle=False) as h:z=dict(h)
            np.testing.assert_array_equal(args['names'],z['axes'])
            np.testing.assert_array_equal(args['t'],z['t'])
            require(np.isfinite(z['vxy']).all() and np.isfinite(z['loads_N']).all() and
                    np.isfinite(z['contact_sq_N_m2s2']).all(),'truth')
            # Same model and mapped indices as the original SR9 reference.
            r=phase.independent(args['cmd'],args['t'],base.old.LAG,args['params'])
            x,walk,repeated,ages=states(raw,z)
            yield key,z,x,walk,repeated,ages,r,raw,args

def calibration(raw,z,w):
    t=z['t'][0]+np.arange(-2800,-2600,20)*1_000_000
    pref,walk,_,_=states(raw,dict(t=t,axes=z['axes']))
    speed=np.abs(pref[:,26:]).max()
    gyro=np.abs(pref[:,7:10]).max()
    require(not walk.any() and speed<.05 and gyro<.05,'moving calibration prefix')
    h,_,_=kinematics(w,z['axes'],pref)
    return h,dict(t0=int(t[0]),t1=int(t[-1]),max_speed=float(speed),max_gyro=float(gyro),
                  static_height_mm=np.round(np.median(h,0)*1000,6).tolist())


def rms(v):
    return float(np.sqrt(np.mean(v*v))) if v.size else None

def stats(v,tag=''):
    v=v[np.isfinite(v)]
    return {tag+k:u for k,u in zip(['n','p50','p95','rms'],[len(v),
            float(np.median(v)) if v.size else None,float(np.quantile(v,.95)) if v.size else None,rms(v)])}

def compare_support(sel,low,truth):
    valid=sel[:,None]
    tp=int((valid&low&truth).sum())
    fp=int((valid&low&~truth).sum())
    fn=int((valid&~low&truth).sum())
    tn=int((valid&~low&~truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None)


def summarize(tag,select,log,tables):
    height=log['height']
    v=log['edge']
    near=height<=.005
    sim=tag['source']=='sim'
    n=int(select.sum())
    assert n
    common=dict(**tag,frames=n)
    mean,velocity=slip.solve(v,near)
    possible=log['pair']
    keep=select&~log['repeat']
    row=dict(**common,**stats(velocity[select],'edge_'),**stats(velocity[keep],'fresh_'),
             **stats(possible[select],'pair_'),**stats(possible[keep],'fresh_pair_'),
             **{f'n{i}':int((near[select].sum(1)==i).sum()) for i in range(1,5)})
    for name in ('centre','wheel','no_leg','no_gyro'):
        row.update(stats(slip.estimate(log[name],near)[select],name+'_'))
    if sim:
        truth=log['loads']>10.
        mu,lower=slip.solve(v,truth)
        delta=np.linalg.norm(mu-log['vxy'],axis=1)
        active=select&(truth.sum(1)>=2)
        raw=np.linalg.norm(v-log['vxy'][:,None],axis=2)
        observed=np.sqrt((raw[active]**2*truth[active]).sum(1)/truth[active].sum(1))
        np.testing.assert_allclose(observed**2,lower[active]**2+delta[active]**2,atol=1e-10)
        require(np.all(possible[active]<=lower[active]+1e-10),'tread bound')
        mask=truth&active[:,None]
        row.update(**stats(lower[select],'loaded_'),**stats(observed,'known_'),
                   **stats(np.linalg.norm(mean[select]-log['vxy'][select],axis=1),'base_error_'),
                   **stats(possible[active],'loaded_pair_'),
                   true_contact_rms=float(np.sqrt(log['sq'][mask].sum()/log['loads'][mask].sum())) if mask.any() else None,
                   **stats(delta[select],'loaded_base_error_'))
    tables['阶段'].append(row)
    for mode,heights in [('raw',height)]+([] if sim else [('static',log['corrected'])]):
        for mm in [2.,5.,10.,20.]:
            low=heights<=mm*.001
            u,r=slip.solve(v,low)
            data=dict(**common,model=mode,mm=mm,**stats(r[select]),
                     mean_wheels=float(np.mean(low[select].sum(1))))
            if sim:
                data.update(stats(np.linalg.norm(u[select]-log['vxy'][select],axis=1),'base_'))
                for floor in [1,10,25]:
                    tables['支撑'].append(dict(**common,mm=mm,threshold_N=floor,
                                         **compare_support(select,low,log['loads']>floor)))
            tables['灵敏度'].append(data)
    for j,leg in enumerate(FEET):
        others=near.copy();others[:,j]=False
        # One other wheel is sufficient for the leave-one-out difference.
        ns=others.sum(1)
        reference=(v*others[:,:,None]).sum(1)/np.maximum(ns,1)[:,None]
        delta=np.linalg.norm(v[:,j]-reference,axis=1)
        for level in ('low','high'):
            sel=select&(near[:,j] if level=='low' else ~near[:,j])
            d=dict(**tag,leg=leg,level=level,frames=int(sel.sum()),
                   **stats(delta[sel&(ns>=1)],'relative_'),**stats(log['spin'][sel,j],'wheel_rad_s_'))
            if sim:
                charged=sel&truth[:,j]
                d.update(loaded=int(charged.sum()),**stats(raw[sel,j],'point_'))
            tables['逐轮'].append(d)


def perframe(key,origin,z,walk,log,ages):
    low=log['height']<=.005
    gap=log['height']
    d=slip.estimate(log['edge'],low)
    for i,t in enumerate(z['t']):
        record=dict(series=key,source=origin,board_ns=int(t),step=i,walk=int(walk[i]),near=int(low[i].sum()),
                    edge=d[i] if np.isfinite(d[i]) else None,pair=log['pair'][i],
                    **{k+'_mm':1000*gap[i,j] for j,k in enumerate(FEET)})
        if origin=='real':
            record.update(joint_age_ms=ages[i,0],imu_age_ms=ages[i,1],mit_age_ms=ages[i,2],
                          same_q_dq=int(log['repeat'][i]))
        else:
            record.update(loaded=int((log['loads'][i]>10).sum()))
        yield record



def checks(raw,z,key,walk,jac,v,tables):
    t=z['t']
    order=[list(raw['joint_names']).index(n) for n in z['axes']]
    i=slip.stamp(raw,t,'send_ns',4)
    jt=raw['send_ns']
    require(i[0]>=10 and i[-1]+10<len(jt) and np.diff(jt[i[0]-10:i[-1]+11]).max()<=4_000_000,'timing')
    pos=raw['q'][:,order]
    vel=raw['dq'][:,order]
    def diff(h):
        return (pos[i+h]-pos[i-h])/((jt[i+h]-jt[i-h])[:,None]*1e-9)
    safe=np.all(np.abs(pos[i[:,None]+np.arange(-5,6),12:])<12.499,1)
    dq=diff(5)
    for j,foot in enumerate(FEET):
        a=j+12
        wall=np.abs(pos[i,a])>=12.499
        for mode,sel in [('walk',walk),('stand',~walk)]:
            ok=sel&safe[:,j]
            tables['轮角'].append(dict(series=key,leg=foot,mode=mode,n=int(sel.sum()),at_limit=int((wall&sel).sum()),
                        high_rate_at_limit=int((wall&sel&(np.abs(vel[i,a])>.5)).sum()),
                        valid=int(ok.sum()),qdiff_safe_rms=rms(dq[ok,a]-vel[i[ok],a]),
                        qdiff_all_rms=rms(dq[sel,a]-vel[i[sel],a])))
    base=np.stack([v['centre'],v['edge']],1)[walk]
    q0=vel[i][walk]
    def record(measure,leg,wheel,velocity):
        delta=velocity[walk]-q0
        du=np.einsum('nckab,nb->ncka',jac[walk],delta)
        data=base+du
        bound=slip.pair_bound(data[:,0],data[:,1])
        tables['时标'].append(dict(series=key,method=measure,leg_packets=leg,wheel_packets=wheel,
                                   **stats(bound),leg_change_rms=rms(delta[:,:12]),wheel_change_rms=rms(delta[:,12:])))
    for leg in (-5,-2,0,2,5):
        for wheel in (-5,-2,0,2,5):
            record('shift',leg,wheel,np.c_[vel[i+leg,:12],vel[i+wheel,12:]])
    for h in (2,5,10):
        record('central',h,0,np.c_[diff(h)[:,:12],vel[i,12:]])

def run(out):
    tables={k:[] for k in ['阶段','支撑','灵敏度','逐轮','逐帧','时标','轮角']}
    meta=dict(device=False,simulation_only=True,history_only=True,wheels=FEET,
              solver=mj.__version__,numpy=np.__version__,
              sources={},code={str(k.relative_to(HERE.parents[2])):sha(k) for k in
                [Path(__file__),HERE/'plan.md',*[Path(m.__file__) for m in (slip,slip_stagger,free,ground_raw,base,phase,geom)]]})
    records={}
    for key,z,x,walk,repeated,ages,r,raw,args in trajectories():
        w=r.world
        h,static=calibration(raw,z,w)
        path=ground_raw.D/'备份/全场母源.npz' if key=='D12' else ground_raw.INPUT/(ground_raw.FILES[key]+'.npz')
        info=dict(start_ns=int(z['t'][0]),end_ns=int(z['t'][-1]),frames=len(x),axes=z['axes'].tolist(),
                  sim_sha256=EXPECTED[key],real_sha256=ground_raw.PINS[path],ages_ms=ages.max(0).tolist(),
                  leg_q_dq_repeat=int(repeated.sum()),static=static)
        meta['sources'][key]=info
        if key=='D12':info['stagger']=slip_stagger.stagger(r,args,raw,z,walk,kinematics,stats)
        for kind,state in [('real',x),('sim',z['x'])]:
            jac=np.empty((len(state),2,4,2,16)) if kind=='real' else None
            height,v,worst=kinematics(w,z['axes'],state,jac)
            info[kind+'_rigid_error']=worst
            log=dict(**v,height=slip.gaps(height,walk,False),walk=walk,
                     repeat=repeated if kind=='real' else np.zeros_like(walk),
                     spin=state[:,38:42],pair=slip.pair_bound(v['centre'],v['edge']))
            if kind=='real':
                checks(raw,z,key,walk,jac,v,tables)
                zero=x.copy()
                zero[:,22:26]=0.
                level,spin,_=kinematics(w,z["axes"],zero)
                np.testing.assert_allclose(level,height,atol=1e-10,rtol=0)
                np.testing.assert_allclose(spin["edge"],v["edge"],atol=1e-10,rtol=0)
                info["zero_wheel_q_max"]=float(np.abs(spin["edge"]-v["edge"]).max())
                log.update(corrected=slip.gaps(np.vstack([h,height]),np.r_[np.zeros(10,bool),walk],True)[10:])
            else:
                log.update(loads=z['loads_N'],sq=z['contact_sq_N_m2s2'],vxy=z['vxy'])
            tables['逐帧'].extend(perframe(key,kind,z,walk,log,ages))
            records[key,kind]=log
        print(key,len(x),walk.sum(),flush=True)
    for kind in ('real','sim'):
        records['C',kind]={name:np.concatenate([records[k,kind][name] for k in DEV]) for name in records[DEV[0],kind]}
    for (key,origin),log in records.items():
        for name,sel in [('walk',log['walk']),('stand',~log['walk'])]:
            summarize(dict(series=key,source=origin,mode=name),sel,log,tables)
    out.mkdir(exist_ok=False)
    for name,rows in tables.items():
        table(out,name,rows)
    meta['outputs']={name:dict(rows=len(tables[name]),sha256=sha(out/(name+'.csv'))) for name in tables}
    with (out/'回执.json').open('x') as f:
        print(json.dumps(meta,allow_nan=False,ensure_ascii=False,indent=2),file=f)
    print('counts',{k:len(v) for k,v in tables.items()})

if __name__=='__main__':run(Path(sys.argv[1]))
