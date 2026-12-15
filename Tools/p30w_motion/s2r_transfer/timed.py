"""Offline matched-clock MuJoCo runs. The only recorded driver input is the SE2 history."""
from pathlib import Path
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_cycle import reclock as r,policy_rebuild as policy
from s2r_rgb.inputs import require,write,sha,MS
from s2r.identify import group,SHA
from s2r.native import trial
from s2r.contact import score

OLD=(1,7,-1)
SYNC=(4,10,-1)
GRID=[SYNC]+[(4,10,ms*2) for ms in range(7)]


def sequence(joint,imu,delays):
    """One scoring interval. All offsets are integer 0.5 ms ticks from score time."""
    require(all(type(x) is int and 0<x<20 for x in [joint,imu])
            and all(type(x) is int and 0<=x<=17 for x in delays),'bad clock')
    reads={((3-age)%20+t,key) for t in (0,20) for age,key in ((joint,'joint'),(imu,'imu'))}
    times=sorted({0,40,3,23,*[x for x,_ in reads],*[t+d for t in (3,23) for d in delays]})
    result=[]
    for a,b in zip(times,times[1:]):
        for tag in ('imu','joint'):
            if (a,tag) in reads:result.append((a,tag,0,0))
        if a in (3,23):result.append((a,'fire',0,0))
        result.append((a,'advance',b-a,(a-3)%20))
    return result


def peaks(target_time,t,du,x):
    require(len(du)==len(target_time) and x.shape==(len(t),du.shape[1]) and
        (np.diff(t)>0).all() and (np.diff(target_time)>0).all(),'data order')
    i=t.searchsorted(target_time)
    require(len(i) and i[0]>0 and i[-1]+9<len(x) and np.diff(t[i[0]-1:i[-1]+10]).max()<=4*MS,'clock gap')
    z=i[:,None]+np.arange(10)
    weight=(du**2).sum(axis=0)
    impact=np.einsum('ij,ikj->jk',du,x[z]-x[z-1])/np.maximum(weight[:,None],1e-12)
    result=[]
    for j,a in enumerate(impact):
        off=int(a.argmax())
        result.append(None if weight[j]<1e-9 or a[off]<=0 else dict(offset=off,
             ms=float(np.median(t[i+off]-target_time)/MS),response=a.tolist()))
    return result


def evidence(raw,split):
    c=policy.clip(raw,split)
    t=c['t']
    j=policy.prior(raw['state_board_ns'],t,0,6*MS)
    i=policy.prior(raw['imu_board_ns'],t,1,16*MS)
    leg=raw['target']
    result=[]
    for a,b in raw['turn_command_board_ns'][2*split:2*split+2]:
        mask=(t>=a+1000*MS)&(t<b-1000*MS)
        idx=c['ids'][mask]
        x,y=leg[idx],leg[idx-1]
        require(np.array_equal(x[:,:,3:5],y[:,:,3:5]),'changing gains')
        du=((x[:,:,:2]-y[:,:,:2])*x[:,:,3:5]).sum(-1)+x[:,:,2]-y[:,:,2]
        z=dict(start=int(a),end=int(b),n=len(idx),joint_ms=float(np.median(t[mask]-raw['state_board_ns'][j[mask]])/MS),
           imu_ms=float(np.median(t[mask]-raw['imu_board_ns'][i[mask]])/MS))
        for field,col in [('effort',2),('velocity',1)]:
            z[field]=peaks(t[mask],raw['state_board_ns'],du,raw['state'][:,:,col])
        result.append(z)
    return result


class Aligned(r.Reclocked):
    def __init__(self,raw,grid,params):
        super().__init__(raw,grid,r.BASE)
        joint,imu,lag=params
        if lag!=-1:self.delay=np.full_like(self.delay,lag)
        self.events=sequence(joint,imu,sorted(set(map(int,self.delay[:,0]))))
        self.log=[]
        self.last_imu=self.last_state=0
        self.dt=.0005
        self.epoch=self.world.data.time
        self.time=0
        self.prior_target=self.world.previous

    def step(self,ignored):
        w,d=self.world,self.data
        for offset,tag,length,age in self.events:
            tick=40*self.count+offset
            if tag=='imu':
                self.omega=d.qvel[3:6].copy()
                self.down=w.gravity()
                self.last_imu=tick
            elif tag=='joint':
                self.pos=d.qpos[w.qi]
                self.vel=d.qvel[w.vi]
                self.last_state=tick
            elif tag=='fire':
                k=len(self.targets)
                self.prior_target=w.previous
                if self.fire[k]:
                    self.log.append([tick,self.last_state,self.last_imu])
                    w.previous=self.actor.step(self.omega,self.down,self.pos,self.vel,[0.,0.,self.filtered[k]])
                self.targets.append(w.previous)
            else:
                self._advance(r.held(self.delay,w.previous,self.prior_target,age),length)
        self.count+=1
        require(abs(d.time-self.epoch-.020*self.count)<1e-8 and not any(x.number for x in d.warning)
            and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'invalid physics')


def wheel_phase(t,real,sim):
    x=np.c_[real,sim]
    t=(t-t[0])/1e9
    x=x-x.mean(axis=0)
    f=np.fft.rfftfreq(65536,.02)
    zone=(f>=1)&(f<=4)
    power=np.abs(np.fft.rfft(np.hanning(len(t))[:,None]*x,65536,axis=0))[zone]
    hz=f[zone][power.argmax(axis=0)]
    centers=np.arange(1.,t[-1]-1.,.5)
    results=[]
    for j in range(4):
        phase=[]
        for tau in centers:
            weight=(1+np.cos(np.pi*np.clip(t-tau,-1,1)))/2
            y=x[:,[j,j+4]]
            y=y-np.average(y,axis=0,weights=weight)
            coeff=(weight*np.exp(-2j*np.pi*hz[j]*t))@y
            strength=(2*np.abs(coeff)/weight.sum())/np.maximum(1e-9,np.sqrt(np.average(y*y,axis=0,weights=weight)))
            if min(strength)<.25:break
            phase.append(np.angle(coeff[1]*np.conj(coeff[0])))
        ph=np.degrees(np.unwrap(phase))
        results.append(dict(real_hz=float(hz[j]),sim_hz=float(hz[j+4]),span_s=float(centers[-1]-centers[0]),
              shift_deg=float(ph[-1]-ph[0]) if len(ph)==len(centers) else None))
    return results


def compare(w,src,raw):
    row,arr=trial(src,raw,1.3,.2,w)
    row.pop('smoothing_half_s')
    score(row,arr,raw)
    log=np.array(w.log)
    arr.update(tick_ns=w.ticks,filtered=w.filtered,fired=w.fire,sim_mit=np.array(w.targets),
       sensor_tick=log)
    names=list(arr['axis_names'])
    t=src['board']
    ix=raw['state_board_ns'].searchsorted(t,side='right')-1
    sim=arr['sim'][:,[26+names.index(n) for n in raw['joint_names'][3::4]]]
    real=raw['state'][ix,3::4,1]
    for (a,b),k in zip(src['edges'],('left','right')):
        mask=(t>=a+1000*MS)&(t<b-1000*MS)
        row[k]=wheel_phase(t[mask],real[mask],sim[mask])
    err=np.asarray(row['per_axis_rmse_rad_or_rad_s'])
    row['pass_count']=int((err<=np.tile([.02,.02,.02,.15],4)).sum())
    return row,arr


def load_raw(path):
    require(sha(path)==SHA,'input digest')
    with np.load(path) as z:return {k:z[k] for k in z.files if k in
        ('joint_names','turn_command_board_ns','state','target','imu','cmd') or k.endswith('board_ns')}


def evaluate(job):
    path,split,params,save,baseline=job
    raw=load_raw(path)
    src=group(raw,split)
    w=Aligned(raw,src['board'],params)
    row,arr=compare(w,src,raw)
    ticks,j,i=arr['sensor_tick'].T
    require(((ticks[1:]-j[1:])==params[0]).all() and ((ticks[1:]-i[1:])==params[1]).all(),'sim sensor age')
    row.update(params=list(params),split=split,updates=len(ticks))
    if params==OLD:
        with np.load(baseline/(('first','second')[split]+'_0_0.59_1.0_0.0_0.0.npz')) as ref:
            for k in ref.files:np.testing.assert_array_equal(ref[k],arr[k])
    if save:
        key=f"g{split+1}_"+"_".join(map(str,params))
        with (save/(key+'.npz')).open('xb') as f:np.savez_compressed(f,**arr)
        row['trace']=key+'.npz'
    return row


def print_result(row):
    print(row['split'],row['params'],[round(row[k],4) for k in
        ['comparison','yaw_rmse_deg','tilt_error_deg','worst_leg_rmse','worst_wheel_rmse']],
        row['pass_count'],[round(row[k][-1]['sim_hz'],3) for k in ('left','right')],flush=True)


def run(path,baseline,dest):
    dest.mkdir()
    raw=load_raw(path)
    write(dest/'plan.json',dict(grid=GRID,source=SHA,script=sha(Path(__file__)),reference=sha(Path(r.__file__)),
        columns=['joint_age_ticks','imu_age_ticks','uniform_ticks_minus1_for_original'],dt_ms=.5,
        split='same session development only',inputs='archived SE2 only',first=evidence(raw,0)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        first=list(pool.map(evaluate,[(path,0,p,dest,baseline) for p in [OLD]+GRID]))
        best=min((r for r in first[1:] if r['stable']),key=lambda v:v['comparison'])
        frozen=dest/'frozen.json'
        write(frozen,dict(first=first,selected=best['params']))
        checks=list(dict.fromkeys([OLD,SYNC,tuple(best['params']),(4,10,12)]))
        second=list(pool.map(evaluate,[(path,1,p,dest,baseline) for p in checks]))
    write(dest/'scores.json',dict(first_sha=sha(frozen),second=second,evidence=evidence(raw,1)))
    for row in first+second:print_result(row)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
