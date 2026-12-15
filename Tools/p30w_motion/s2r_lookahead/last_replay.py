"""Condition the hashed ONNX models on strictly earlier real packets and on frozen synthetic inputs."""
import itertools,json,sys
from pathlib import Path
import numpy as np
from s2r_contact import policy_clock as clock
from s2r_contact.policy import prior
from s2r_coasting.brake_sim import labels,DEV,CHECK,require,sha,read,MS
from s2r_sweep.clock_review import table
from .last_math import GROUPS,COLUMNS,slots,swap,shapley
from .last_roll import HERE,store

NOM=(0,1,1450,0)


def infer(d,x):
    y=[]
    d.walk.reset()
    d.stand.reset()
    for i,r in enumerate(x):
        a=d.stand if i==5 else d.walk
        u=a.step(r[:3],r[3:6],r[6:6+a.size],r[22:22+a.size],r[-3:],previous=r[38:38+a.size])
        y.append(np.r_[u[:12,0],np.zeros(4) if i==5 else u[12:,1]])
    return np.asarray(y)


def rms(d):return float(np.sqrt(np.mean(np.square(d))))


def err(guess,truth):
    a=guess[-2:]-truth[-2:]
    y=guess[-1,:4]-guess[-2,:4]
    dy=y-(truth[-1,:4]-truth[-2,:4])
    return dict(walk_hip=rms(a[0,:4]),stand_hip=rms(a[1,:4]),hip_loss=float(np.mean(dy*dy)),
        jump_error=rms(dy),max_jump=max(abs(y)),hit=int(max(abs(y))>=.20),
        leg=rms(a[:,:12]),wheel=rms(a[0,12:]),leg_peak=max(abs(a[:,:12]).ravel()),
        wheel_peak=max(abs(a[0,12:])),paired_peak=max(abs(a).ravel()),
        paired_exact=int(np.max(abs(a))<=1e-5))


def measured(raw,args,d,at):
    order=[list(raw['joint_names']).index(k) for k in args['names']]
    require(tuple(args['names'])==d.walk.names,'wrong axes')
    t=raw['raw_target_send_ns']
    u=raw['raw_target']
    j=t.searchsorted(at)
    ii=slots(u,j)
    mt=t[ii]
    target=u[ii][:,order,:6]
    hist=u[ii-1][:,order,:6]
    require(np.all(target[:5,12:,4]==3) and np.all(target[-1,12:,4]==5),'mode')
    prior_act=np.array([d.walk.previous_action(z) for z in hist])
    prior_act[-1]=0
    begin=t.searchsorted(args["t"][0]-3000*MS)
    ticks=t[np.arange(j,begin,-5)[::-1]]
    require(max(abs(np.diff(ticks)-10*MS))<MS,'tick spacing')
    cmd=dict(cmd=raw['cmd'],cmd_board_ns=raw['cmd_t'])
    prof={}
    for lag in (0,1450,2000):
        request=clock.full_request(cmd,ticks,lag)
        require(not np.any(request[ticks>=args["t"][0],0:2]),"unexpected translation")
        prof[lag]=clock.smooth(request,True)
    ids=ticks.searchsorted(mt)
    np.testing.assert_array_equal(ticks[ids],mt)
    jt=raw['send_ns']
    it=raw['raw_imu_send_ns']
    def sample(js,ims,lag,delay,guard=0):
        a= prior.prior(jt,mt-guard*1000,js,6*MS)
        b=prior.prior(it,mt-guard*1000,ims,18*MS)
        imu=raw['raw_imu'][b]
        q=imu[:,6:10]
        norms=np.linalg.norm(q,axis=1,keepdims=True)
        require(np.max(abs(norms-1))<.02,'IMU norm')
        h,k,l,m=(q/norms).T
        down=-np.stack([2*(h*l-k*m),2*(k*l+h*m),1-2*(h*h+k*k)],axis=1)
        cmd=prof[lag][ids-delay]
        mode=np.sum(cmd**2,axis=1)>prior.CFG['cutoff_value']
        match=bool(mode[:5].all() and not mode[-1])
        last_walking=(prof[lag][-2-delay]**2).sum()>prior.CFG['cutoff_value']
        return np.c_[imu[:,3:6],down,raw['q'][a][:,order],raw['dq'][a][:,order],prior_act,cmd],jt[a],it[b],int(match and last_walking)
    return mt,prior.active(target),sample


def event(out,d,raw,args,e,at,sim,ts,ys,cl):
    mt,truth,get=measured(raw,args,d,at)
    real,jt,it,mode=get(*NOM)
    pred=infer(d,sim)
    gap=max(abs(pred[-2:]-ys[-2:]).ravel())
    require(gap<=1e-5,'failed to recover synthetic MIT')
    profile=[]
    timing=[]
    changes=[]
    estimates=[]
    for k in range(6):
        rec=dict(event=e,frame=k-5,real_ns=mt[k],sim_ns=ts[k],difference_ms=(ts[k]-mt[k])/MS,
              joint_ms=(mt[k]-jt[k])/MS,imu_ms=(mt[k]-it[k])/MS,
              sim_joint_ms=(cl[k,0]-cl[k,1])*.5,sim_imu_ms=(cl[k,0]-cl[k,2])*.5,
              real_cmd=real[k,-1],sim_cmd=sim[k,-1],nominal_mode=mode,sim_check=gap)
        for field,col in [('gyro',slice(0,3)),('gravity',slice(3,6)),('q',slice(6,18)),('dq',slice(22,34)),
                          ('wheel_dq',slice(34,38)),('prior',slice(38,54)),('cmd',slice(54,57))]:
            rec[field+'_diff']=rms(real[k,col]-sim[k,col])
        profile.append(rec)
    for js,ims,lag,delay in itertools.product((0,1),(0,1,2),(0,1450,2000),(0,1)):
        x,_,_,allowed=get(js,ims,lag,delay)
        z=infer(d,x)
        timing.append(dict(event=e,joint_skip=js,imu_skip=ims,guard_us=lag,cmd_delay=delay,
                nominal=int((js,ims,lag,delay)==NOM),mode_consistent=allowed,walk_cmd=x[-2,-1],
                stand_cmd=x[-1,-1],**err(z,truth)))
    for part,masks in [('all',range(32)),('now',(1,2,4,8,16,31)),('history',(1,2,4,8,16,31))]:
        for mask in masks:
            x=swap(sim,real,mask,part)
            y=infer(d,x)
            estimates.append(y)
            changes.append(dict(event=e,part=part,mask=mask,
                      groups='+'.join(g for j,g in enumerate(GROUPS) if mask&(1<<j)) or 'none',
                      ref_jump=max(abs(truth[-1,:4]-truth[-2,:4])),**err(y,truth)))
    summary=dict(event=e,age_ms=(mt[-1]-mt[-2])/MS,sim_age_ms=(ts[-1]-ts[-2])/MS,
                 sim_verified=gap,nominal_mode=mode,real_jump=changes[0]['ref_jump'],
                 real_hit=int(changes[0]['ref_jump']>=.2))
    for tag,k in [('sim',0),('real',31),('now',37),('history',43)]:
        for key in ('walk_hip','stand_hip','jump_error','max_jump','hit','leg','wheel','paired_exact'):
            summary[f'{tag}_{key}']=changes[k][key]
    loss=[r['hip_loss'] for r in changes[:32]]
    phi=shapley(loss)
    require(np.isclose(sum(phi),loss[0]-loss[-1]),'factorization')
    summary.update(zip(GROUPS,phi))
    with (out/(e+'_输入.npz')).open('xb') as f:
        np.savez_compressed(f,axes=args['names'],real=real,sim=sim,mt=mt,ts=ts,jt=jt,it=it,
                            truth=truth,baseline=ys,pred=estimates)
    print(e,mode,*(round(float(summary[k]),7) for k in ('sim_verified','real_jump','real_max_jump','real_leg','real_wheel')),flush=True)
    return profile,timing,changes,summary


def main(out):
    clock.WORK=HERE
    d=prior.Driver('zero')
    require(d.walk._length==d.stand._length==5,'history length')
    inputs=[];timing=[];changes=[];summary=[]
    for keys in (DEV,CHECK):
        stage=json.loads((out/(keys[0][0]+'策略.json')).read_text())
        if keys==CHECK:require(stage['c_prior']==sha(out/'C策略.json'),'C lock')
        for key,raw,args,_ in read(keys):
            p=out/(key+'.npz')
            require(stage['files'][key]==sha(p),'sim input')
            with np.load(p) as z:
                for n,(e,at) in enumerate(labels(raw,key).items()):
                    x,a,b,r=event(out,d,raw,args,e,at,z['x'][n],z['t'][n],z['targets'][n],z['clock'][n])
                    inputs.extend(x);timing.extend(a);changes.extend(b);summary.append(r)
    rows=dict(输入=inputs,重算=changes,时相=timing,汇总=summary)
    for k,v in rows.items():table(out,k,v)
    store(out/'回执.json',dict(files={f.name:sha(f) for f in out.iterdir() if f.suffix in ('.npz','.csv','.json')},
         rows={k:len(v) for k,v in rows.items()},group=GROUPS,
         shape='gyro3 gravity3 position16 velocity16 previous16 command3. Active target = position12 velocity4.',
         scope='C and D old recordings. Diagnostic frozen-clock, conditional targets only.'))
    print({k:len(v) for k,v in rows.items()})


if __name__=='__main__':main(Path(sys.argv[1]))
