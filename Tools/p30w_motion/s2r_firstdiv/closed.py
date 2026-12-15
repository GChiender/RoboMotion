"""Compare measured, one-step, recurrent and free MIT on two distinct start conventions."""
from .memory import *
from .local import age,past,held_control,forked
from s2r_floorframe.policy import mj,arm_tape,material,replay,STEP
from s2r_floorframe.score import LIMITS
import copy
def construct(x,b):
    w=x.world
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    it=past(x.it,x.it,b+1)
    jt=past(x.jt,x.jt,b+1)
    imu=x.imu[:len(it)];j=x.j[:len(jt)]
    d,_=ref.dr.s.initialize(w,ids,imu[-1],*j[-1].T,1)
    hist=slice(-25,None)
    v,_,sig=material(w,ids,it[hist],imu[hist],jt,j)
    d.qvel[:3]=v['gap120']
    mj.mj_forward(w.model,d);d.qacc_warmstart[:]=0.
    return d,sig

def snapshot(w,d):
    return np.r_[d.qpos[:7],d.qvel[3:6],d.qpos[w.qi],d.qvel[w.vi]]

def step_local(w,seed,prior_control,shaped,ages):
    """Only one seed and shaped velocities. No measured feedback past the cut."""
    j,g=ages
    require(3<=j<40 and 3<=g<40 and shaped.shape==(24,3) and
            (np.sum(shaped**2,axis=1)>prior.CFG['cutoff_value']).all(),'walk input')
    feed=Feed(prior.Driver('zero'),'limited')
    feed.driver.mode=False
    d=copy.copy(seed)
    states=[];targets=[];ctrl=[]
    for i in range(3+960):
        states.append(snapshot(w,d))
        if i<3:u=prior_control
        else:
            if (i-3)%40==0:
                js=states[max(0,i-j)]
                imu=states[max(0,i-g)]
                rot=np.empty(9)
                mj.mju_quat2Mat(rot,imu[3:7])
                targets.append(feed.action(True,imu[7:10],-rot[6:9],js[10:26],js[26:],shaped[len(targets)]))
            u=held_control(targets,prior_control,i-3)
        ctrl.append(u)
        q,v,ff,kp,kd,max_u=u.T
        tau=ff+kp*(q-d.qpos[w.qi])+kd*(v-d.qvel[w.vi])
        bounds=np.minimum(max_u,w.limit)
        d.ctrl[w.ai]=np.clip(tau,-bounds,bounds)
        mj.mj_step(w.model,d)
    ctrl=np.stack(ctrl)
    history,torque=replay(w,seed,ctrl)
    np.testing.assert_array_equal(history,np.stack(states))
    return history,torque,ctrl,np.array(targets)

def calculate(x,label,when,d,b,g,arm,res,targets):
    h,t,c=res
    signature=digest(h,t)
    first=digest(h[0])
    base=dict(clip=label,origin=when,arm=arm,b_ns=b,initial=first,trace=signature,commands=digest(c))
    with patch.object(ref,'PERIODS',(40,120,240,480)):
        rows=ref.compare(base,x.jt,x.j,x.it,x.imu,g,h)
    for row in rows:
        row.update(all_ok=int(all(row[k]<=r for k,r in LIMITS.items())))
        z=(g>=b)&(g<b+row['ms']*MS)
        delta=c[z]-targets[z]
        row.update(hip_q=rms(delta[:,:4,0]),wheel_v=rms(delta[:,12:,1]))
    return rows
def run(dest):
    dest.mkdir()
    x=prepare()
    obs,j,i,info=warm(x)
    tapes={'continuous':x.z['mit'],'sensors':modified(x,15,obs),'teacher':modified(x,31,obs)}
    cross=read(OLD/'同起点/重置.csv')
    rows=[];prefix=[];events=[];pairs=[]
    starts=np.flatnonzero(x.mode&~np.r_[True,x.mode[:-1]])
    require(len(starts)==4,'segments')
    for s,k in zip(x.sg,starts,strict=True):
        label=s['clip']
        require(x.pub[k]==s['start'] and x.mode[k:k+48].all(),'mode support')
        for when in ['observed','causal']:
            if when=='observed':
                b=int(x.it[x.it.searchsorted(s['start'])])
                cut=b
            else:
                b=int(x.st[k]);cut=b-3*STEP
            grid=np.arange(cut,b+480*MS,STEP,dtype=np.int64)
            seed,sig=construct(x,cut)
            raw=arm_tape('record',cut,grid,x.tx,x.u,None,None)
            compared={}
            for arm in ['raw',*tapes]:
                if arm=='raw':c=raw
                elif when=='causal':c=forked(cut,grid,x.tx,x.u,x.st,tapes[arm])
                else:c=arm_tape('free',cut,grid,x.tx,x.u,x.st,tapes[arm])
                t=replay(x.world,seed,c)
                out=calculate(x,label,when,seed,b,grid,arm,(*t,c),raw)
                if when=='observed' and arm in ('raw','continuous'):
                    for z in out[1::2]:
                        old,=[r for r in cross if r['clip']==label and r['ms']==str(z['ms']) and r['arm']==('raw' if arm=='raw' else 'pred')]
                        for field in ['hip','leg8','gyro','wheel','tilt','worst']:
                            require(float(old[field])==z[field],'reference '+field)
                rows.extend(out)
                compared[arm]=out
            if when=='observed':continue
            p=x.tx.searchsorted(cut)-1
            prior_control=x.u[p].copy()
            require(x.tx[p]<cut and np.all(prior_control[12:,4]==5),'pre-switch')
            jn=int(past(x.jt,x.jt,cut+1)[-1])
            gn=int(past(x.it,x.it,cut+1)[-1])
            ages=age(b,jn,STEP),age(b,gn,STEP)
            prefix.append(dict(clip=label,first=b,cut=cut,tx=x.tx[p],joint=jn,imu=gn,lag_joint=ages[0]*.5,
                lag_imu=ages[1]*.5,seed=sig,earliest_real=x.pub[k],duration=480,prior=digest(prior_control)))
            for name,lag in [('local',(4,10)),('sampled',ages)]:
                h,t,c,u=step_local(x.world,seed,prior_control,x.z['shaped'][k:k+48:2].copy(),lag)
                out=calculate(x,label,when,seed,b,grid,name,(h,t,c),raw)
                rows.extend(out);compared[name]=out
                src=x.real[k:k+48:2]
                require(np.max(abs(u[0,:12,0]-src[0,:12,0]))<=1.e-6 and
                    np.max(abs(u[0,12:,1]-src[0,12:,1]))<=1.e-5,'shared first target')
                for n,v in enumerate(prior.active(u-src)):
                    events.append(dict(clip=label,arm=name,index=n,ms=n*20,hip=rms(v[:4]),leg8=rms(v[4:12]),wheel=rms(v[12:]),
                                       exact=int(not len(missed(v[None,:]))),command=digest(u[n])))
            for r in compared.values():require(r[0]['initial']==compared['raw'][0]['initial'],'seed')
            for ix in range(4):
                for field in ['hip','leg8','wheel','gyro','tilt','worst','hip_q','wheel_v']:
                    pairs.append(dict(clip=label,ms=compared['raw'][ix]['ms'],field=field,**{k:r[ix][field] for k,r in compared.items()}))
    dump(dest/'轨迹.csv',rows);dump(dest/'切入.csv',prefix);dump(dest/'输出.csv',events);dump(dest/'比较.csv',pairs)
    put(dest/'来源.json',dict(source=sha(Path(__file__)),local=sha(Path(__file__).with_name('local.py')),base=PIN,plan=sha(HERE/'闭环.md')))
    for r in rows:
        if r['ms']==480:print(r['clip'],r['origin'],r['arm'],*[round(r[k],5) for k in ('hip','leg8','wheel','gyro','tilt','hip_q','wheel_v')],r['all_ok'])
if __name__=='__main__':run(Path(sys.argv[1]))
