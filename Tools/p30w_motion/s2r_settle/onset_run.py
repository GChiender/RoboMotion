"""Short C/D same-command simulations. Counterfactual leg hold is labelled separately."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
import joint_response as jr
from s2r_clock import onset as original
from s2r_clock.edge import AXES,MS,STATE,TARGET
from s2r_contact import full, body as b, tune, history
from s2r_contact.catalog import require,sha,read,load,write,csv_out
from s2r_rgb import contact_static as static
from s2r_traction import speed, grid as traction
from .onset import stationary,settle,compare

MODES=('base','roll','z','plane','load','combine','hold_leg','fast','fast_combine',
       'ice','prior','prior_combine','rr1','rr3','rr6','rr1_combine','rr3_combine','rr6_combine')
W=b.W


def prefix(d,x,i,bot):
    a,h=x['t'][i],x['hs'][i]
    k=b.imu_index(x,i)
    def cut(name):
        t=d[name+'_board_ns']
        r=d[name+'_host_mono_ns']
        mask=(t<=a)&(r<=h)
        return t[mask],r[mask],d[name][mask]
    t,hs,s=cut('state')
    tu,hu,imu=cut('imu')
    tc,hc,cmd=cut('target')
    require(t[-1]==a and hu[-1]==x['hu'][k] and tu[-1]==x['tu'][k],'causality')
    quiet=stationary(a,h,t,hs,s[:,:,1],tu,hu,imu[:,3:6],tc,hc,cmd[:,W,1])
    start=speed.anchor(tu,imu,t,s,a)
    acc,_=speed.inertial(tu,imu,start)
    j=tu.searchsorted(start)-1
    vel=speed.integral(tu[j:],acc[j:],.5)[-1]
    init=b.gravity.initial(dict(q=s[-1,:,0],dq=s[-1,:,1],imu=imu[-1]),x['R'])
    q=init['imu'][6:10]
    n,res=static.plane(*static.Geometry(bot.model)(init['q']))
    angle=static.angle(static.up(q),n)
    u,_,_=static.fit_rot(static.up(q),n)
    z=b.gravity.rotate(q[None],u.T)[0]
    np.testing.assert_allclose(static.up(z),n,atol=1e-8)
    return dict(quiet=bool(quiet),anchor=int(start),imu=int(tu[-1]),vel=vel,q=z,
        correction_deg=angle,residual_mm=1000*res,last_cmd=int(tc[-1]))


def run_sim(x,i,mit,age,bot,par,ctx,mode):
    # Changes are local to this replay. mj_step records force at the pre-step state.
    logs={}
    advance=mj.mj_step
    old=b.D.ground_height
    dig=mj.mj_forward
    ids=b.c.ids(bot.model)
    norm=[]
    moment=[]
    vi=[bot.model.joint(AXES[j]).dofadr[0] for j in W]
    def step(m,d):
        advance(m,d)
        norm.append(b.c.normals(m,d,ids))
        loss=d.efc_type==mj.mjtConstraint.mjCNSTR_FRICTION_DOF
        dry=np.bincount(d.efc_id[loss],weights=d.efc_force[loss],minlength=m.nv)[vi]
        moment.append(d.qfrc_constraint[vi]-dry)
    def launch(m,d):
        if mode=='ice':
            for g in ids:
                m.geom_priority[g]=1
                m.geom_condim[g]=3
                m.geom_friction[g,:]=[1e-6,0.,0.]
        if mode.startswith('prior'):traction.apply(m,(.5,.009,.9,100.,.001,0.))
        if mode.startswith('rr'):traction.apply(m,(.7,.005,.9,100.,.001*int(mode[2]),0.))
        if mode.startswith('fast'):
            dv=[m.joint(AXES[j]).dofadr[0] for j in W]
            m.dof_solref[dv,0]=.001  # twice maximum solver step
        combined=mode=='combine' or mode.endswith('_combine')
        align=ctx['quiet'] and (mode=='plane' or combined)
        loaded=ctx['quiet'] and (mode=='load' or combined)
        def gaps():
            jj=list(ids)
            return static.relative(d.geom_xpos[jj,2],d.geom_xmat[jj,8])*1000
        gap0=gaps()
        if align:
            d.qpos[3:7]=ctx['q'][[3,0,1,2]]
            mj.mj_kinematics(m,d)
        height=old(m,d)
        gap=gaps()
        if mode=='roll':d.qvel[:3]=b.estimate(m,d)
        if (mode=='z' or combined) and (mode=='z' or not ctx['quiet']):
            d.qvel[2]=ctx['vel'][2]
        weight=-mj.mj_getTotalmass(m)*m.opt.gravity[2]
        def force(delta):
            p=mj.MjData(m)
            p.qpos[:]=d.qpos
            p.qvel[:]=d.qvel
            p.qpos[2]=height-delta
            p.ctrl[:]=ctrl
            dig(m,p)
            return sum(b.c.normals(m,p,ids))
        delta=0.
        if loaded:
            delay=b.D.parameter_arrays(par)[0]
            a=x['t'][i]
            prev=x['tc'].searchsorted(a-delay,'right')-1
            require(np.all(x['hc'][prev]<=x['hs'][i]),'MIT not yet available at initialization')
            ctrl=np.zeros(m.nu)
            for j,n in enumerate(AXES):
                p,u,ff,kp,kd,cap=x['u'][prev[j],j]
                q=d.qpos[m.joint(n).qposadr[0]]
                v=d.qvel[m.joint(n).dofadr[0]]
                limit=min(cap,bot.limits[j])
                ctrl[m.actuator('motor_'+n).id]=np.clip(ff+kp*(p-q)+kd*(u-v),-limit,limit)
            delta=settle(force,weight)
        logs.update(align=int(align),loaded=int(loaded),gap0_mm=max(gap0),gap_mm=max(gap),
            compression_mm=delta*1000,vx=d.qvel[0],vy=d.qvel[1],vz=d.qvel[2],weight_n=weight)
        return height-delta
    def simulate(bot,a,end,init,tc,u,par):
        if mode=='hold_leg':
            # Artificial control: break pre-onset leg excitation; preserve all wheel MIT.
            u=u.copy()
            j=tc.searchsorted(a,'right')-1
            k=tc.searchsorted(mit)
            u[j:k,b.LEGS]=u[j,b.LEGS]
        result=standard(bot,a,end,init,tc,u,par)
        logs['mit_used']=u.copy()
        logs['xyz']=result['base_xyz']
        logs['gyro']=result['gyro']@x['R']
        return result
    standard=b.D.simulate
    with patch.object(b.D,'ground_height',launch),patch.object(mj,'mj_step',step),patch.object(b.D,'simulate',simulate):
        # Effective publication indices use the same board clock for all axes, also during holds.
        out=original.integrate(x,mit,age,bot,par)
    out.update(gyro=logs.pop('gyro'),mit=logs.pop('mit_used'),base_xyz=logs.pop('xyz'),normal=np.array(norm),contact_nm=np.array(moment))
    require(len(out['t_ns'])==len(norm)+1,'force clock')
    logs.update(start_n=sum(norm[0]),peak10_n=max(out['normal'][(out['t_ns'][:-1]-x['t'][i])<10*MS].sum(1)))
    return logs,out


def diagnostics(x,mit,sim,j,fit):
    st=x['t']
    sel=(st>=mit-30*MS)&(st<mit)
    tgt=(st>=mit)&(st<=mit+60*MS)
    tick=sim['t_ns']-mit
    v=np.interp(st-mit,tick,sim['dq'][:,j])
    q=np.interp(st[sel]-mit,tick,np.unwrap(sim['q'][:,j]))
    obs=x['state'][:,j,1]
    c=len(q)//2
    drift=np.median(q[c:])-np.median(q[:c])
    fast=abs(v[sel])>fit['dq_threshold_rad_s']
    reason=[]
    if (fast[1:]&fast[:-1]).any():reason.append('velocity')
    if abs(drift)>.0015:reason.append('position')
    rms=lambda y:float(np.mean(y*y)**.5)
    wheel=W.index(j)
    dt=np.maximum(0,np.minimum(tick[1:],0)-np.maximum(tick[:-1],-30*MS))
    require(sum(dt)==30*MS,'time')
    return dict(pre_contact_abs_nm=abs(sim['contact_nm'][:,wheel])@dt/sum(dt),
        pre_v_real=np.median(obs[sel]),pre_v_sim=np.median(v[sel]),
        pre_rms_real=rms(obs[sel]),pre_rms_sim=rms(v[sel]),
        pre_error=rms(v[sel]-obs[sel]),post_error=rms(v[tgt]-obs[tgt]),
        pre_drift_rad=drift,trigger='+'.join(reason) or 'other',
        pre_force_n=sim['normal'][:,wheel]@dt/sum(dt),
        post_force_n=sim['normal'][:,wheel]@np.maximum(0,np.minimum(tick[1:],60*MS)-np.maximum(tick[:-1],0))/(60*MS))


def trial(job):
    src,raw,prev,resp,out,name,truth,grid=job
    old=load(src/'inputs.json')['data']
    _,x=full.data(old,name,raw,prev,b.load(src,'D1L')['R'])
    if name[0]=='C':d,_=history.convert(prev/old[name]['source'])
    else:
        with np.load(raw) as f:d=dict(f)
    mit=int(truth[0]['mit_ns'])
    z=x['tc'].searchsorted(mit)
    changes=[]
    for j,n in enumerate(AXES):
        altered=np.flatnonzero(x['u'][z,j]!=x['u'][z-1,j])
        changes.append(dict(joint=n,field=TARGET[altered[0]],send_ns=mit,mono_ns=int(x['hc'][z])))
    w=dict(joint_names=AXES,state_fields=STATE,target_fields=TARGET[:6],state=x['state'],target=x['u'],
           state_send_ns=x['t'],state_mono_ns=x['hs'],target_send_ns=x['tc'],target_mono_ns=x['hc'])
    a,bins=[],[]
    for model in ('fit1','sr9'):
        bot,par=tune.make(grid[model],tune.BASE)
        for age in (100,50,200):
            i=x['t'].searchsorted(mit-age*MS,'right')-1
            ctx=prefix(d,x,i,bot)
            path=resp/f'{name}_{model}_{age}.npz'
            require(sha(path)==next(r['sha256'] for r in read(resp/'索引.csv') if r['file']==path.name),'old hash')
            with np.load(path) as ref:prior=dict(ref)
            for mode in MODES:
                if model=='sr9' and mode.startswith('fast'):continue
                logs,sim=run_sim(x,i,mit,age,bot,par,ctx,mode)
                if mode=='base':
                    for key in prior:np.testing.assert_array_equal(prior[key],sim[key])
                if mode!='hold_leg':np.testing.assert_array_equal(sim['mit'],prior['mit'])
                else:np.testing.assert_array_equal(sim['mit'][:,W],prior['mit'][:,W])
                st=x['t']-mit
                tu=x['tu']-mit
                jmask=(st>=0)&(st<=60*MS)
                imask=(tu>=0)&(tu<=60*MS)
                def error(y,query,ref):
                    actual=np.stack([np.interp(query,sim['t_ns']-mit,v) for v in y.T],1)
                    return np.mean((actual-ref)**2)**.5
                logs.update(leg_after=error(sim['q'][:,b.LEGS],st[jmask],x['state'][jmask][:,b.LEGS,0]),
                    wheel_after=error(sim['dq'][:,W],st[jmask],x['state'][jmask][:,W,1]),
                    gyro_after=error(sim['gyro'],tu[imask],x['imu'][imask,3:6]))
                trial=dict(turn=name,model=model,age=age,mode=mode,mit_ns=mit)
                vals=jr.estimate_response(w,dict(changes=changes),sim)['joints']
                for j,row in enumerate(truth):
                    if row['observable']!='1':continue
                    r,s=vals[j]['real'],vals[j]['sim']
                    require(r['channel']=='dq' and float(row['upper_ms'])==r['delay_ms'],'old edge')
                    a.append(dict(**trial,joint=row['joint'],status=s['status'],channel=s['channel'],
                        real_ms=r['delay_ms'],sim_ms=s['delay_ms'],**original.difference(r,s),
                        real_gate=r['dq_threshold_rad_s'],sim_gate=s['dq_threshold_rad_s'],
                        **diagnostics(x,mit,sim,j,s)))
                f=out/f'{name}_{model}_{age}_{mode}.npz'
                with f.open('xb') as h:np.savez_compressed(h,**sim)
                bins.append(dict(**trial,**logs,first_state=int(x['t'][i]),quiet=ctx['quiet'],
                     anchor=ctx['anchor'],imu=ctx['imu'],cmd=ctx['last_cmd'],leak_z=ctx['vel'][2],
                     plane_deg=ctx['correction_deg'],residual_mm=ctx['residual_mm'],
                     leg_excitation_rad=max(abs(x['u'][z-1,b.LEGS,0]-x['u'][x['tc'].searchsorted(x['t'][i],'right')-1,b.LEGS,0])),
                     file=f.name,sha256=sha(f),source_sha256=sha(path)))
    print(name,len(a),len(bins),flush=True)
    return a,bins


def run(src,raw,prev,edge,resp,out):
    out.mkdir()
    truth=read(edge/'起转128.csv')
    cfg=load(resp/'design.json')
    require(sha(edge/'起转128.csv')==cfg['source'] and cfg['estimator']==sha(Path(jr.__file__)) and
            sha(Path(original.__file__))==cfg['code'],'controls')
    names=list(dict.fromkeys(r['turn'] for r in truth))
    jobs=[(src,raw,prev,resp,out,n,[r for r in truth if r['turn']==n],cfg['grid']) for n in names]
    write(out/'设计.json',dict(code=sha(Path(__file__)),functions=sha(Path(__file__).with_name('onset.py')),
        numpy=np.__version__,mujoco=mj.__version__,modes=MODES,age=[100,50,200],models=['sr9','fit1'],
        design=cfg,old=sha(resp/'逐轴.csv'),index=sha(src/'inputs.json'),raw=sha(raw),prior=sha(resp/'索引.csv')))
    with ProcessPoolExecutor(max_workers=4) as pool:res=list(pool.map(trial,jobs))
    rows=[r for group,_ in res for r in group]
    runs=[r for _,group in res for r in group]
    require(len(rows)==2142 and len(runs)==816,'size')
    csv_out(out/'逐边沿.csv',rows)
    csv_out(out/'初态.csv',runs)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
