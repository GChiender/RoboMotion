"""Full uncorrected MIT sequences. Large tilt after loss of balance is censored, never reset."""
from pathlib import Path
import sys,json
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import body as b, history, tune,transfer
from .selection import sha,require,MS,write,SHA,st,gravity
from .transfer import csv_out,timed
from .policy_closed import free,bare


def first_tip(q):
    z=b.up(q)[:,2]
    require(np.isfinite(z).all(),'tilt')
    bad=np.flatnonzero(z<np.cos(np.pi/4)-1e-12)
    return int(bad[0]) if bad.size else None


def scores(x,a,stop):
    fs=(x['ns']>a)&(x['ns']<=stop)
    fi=(x['imu_ns']>a)&(x['imu_ns']<=stop)
    require(fs.any() and fi.any(),'score span')
    return b.summary(dict(q_or_v_error=x['q_or_v_error'][fs],gyro_error=x['gyro_error'][fi],
          tilt=x['tilt'][fi],yaw_error=x['yaw_error'][fi]))


def data(old,name,rawpath,prev,R):
    if name.startswith('D'):
        require(sha(rawpath)==SHA,'input')
        with np.load(rawpath) as f:d=dict(f)
        split=int(name[1])-1
        a=d['turn_command_board_ns'][2*split+(1 if name.endswith('R') else 0),0]
        stop=d['turn_command_board_ns'][2*split+1,1]
    else:
        path=prev/old[name]['source']
        require(sha(path)==old[name]['source_sha256'],'old')
        d,_=history.convert(path)
        a,stop=d['turn_command_board_ns'][0]
    t=d['state_board_ns']
    l=t.searchsorted(a-200*MS,'right')-1
    r=t.searchsorted(stop+1500*MS,'right')
    step=t[l:r]
    require(l>=0 and r<len(t) and 0<np.diff(step).min() and np.diff(step).max()<=4*MS,'state gap')
    s=d['state'][l:r]
    require(np.all(s[:,:,5]==4096) and np.all(s[:,:,6]==0),'state')
    def take(k):
        t=d[k+'_board_ns']
        i,j=t.searchsorted([step[0]-30*MS,step[-1]+6*MS])
        require(i>0 and j<len(t) and np.diff(t[i:j]).min()>0 and np.diff(t[i:j]).max()<=
                (10 if k=='imu' else 4)*MS,'gap')
        return t[i:j],d[k][i:j],d[k+'_host_mono_ns'][i:j]
    tc,u,hc=take('target')
    tu,im,hu=take('imu')
    st.check_heart(u[:,:,6])
    st.check_imu(tu,im)
    return a,dict(t=step,state=s,tc=tc,u=u[:,:,:6],tu=tu,imu=im,hs=d['state_host_mono_ns'][l:r],hc=hc,hu=hu,
                  label=np.zeros((r-l,4),int),R=R)


def motion(job):
    src,rawpath,prev,old,out,key,name,wh,leg=job
    R=b.load(src,'D1L')['R']
    a,x=data(old,name,rawpath,prev,R)
    bot,par=tune.make(wh,leg)
    # Original whole-body integration, observing the quaternion at every MuJoCo step.
    read=gravity.sensor
    z={}
    def sensor(d,r):
        y=read(d,r)
        tip=first_tip(y['quat_xyzw'])
        z.update(tip=(None if tip is None else int(y['t_ns'][tip])),
           peak=float(np.degrees(np.arccos(np.clip(np.min(b.up(y['quat_xyzw'])[:,2]),-1.,1.)))))
        return y
    with patch.object(gravity,'sensor',sensor):
        trace=b.segment(bot,par,x,0,len(x['t'])-1,False,False)
    trace.pop('label')
    path=out/(name+'_'+key+'.npz')
    with path.open('xb') as f:np.savez_compressed(f,**trace)
    end=x['t'][-1]
    limit=end if z['tip'] is None else z['tip']-1
    row=dict(name=name,key=key,file=path.name,sha256=sha(path),tip_s=(None if z['tip'] is None else float((z['tip']-a)*1e-9)),
        peak_tilt=z['peak'],length_s=float((end-a)*1e-9),anchor_ns=int(a))
    return row,[dict(name=name,key=key,until=s,**scores(trace,a,a+int(s*1e9)))
                for s in (.2,.5,1.,2.,3.,5.,8.) if a+int(s*1e9)<=limit]


def autonomous(job):
    rawpath,pol,out,g,key,wh,leg=job
    lag=json.loads((pol/'freeze.json').read_text())['guard_us']
    raw=timed.load_raw(rawpath)
    sg=timed.group(raw,g-1)
    bot,par=tune.make(wh,leg)
    def load_model(p,base):return bot,par
    def apply(m,p):
        for k in ('dof_armature','dof_damping','dof_frictionloss','geom_friction','actuator_gainprm'):
            getattr(m,k)[:]=getattr(bot.model,k)
        if p[1] or leg!=list(tune.BASE):transfer.mj.mj_setConst(m,transfer.mj.MjData(m))
    aligned=timed.Aligned
    def make(d,t,_):
        with patch.object(transfer,'model',load_model),patch.object(transfer,'set_spin',apply):
            return transfer.Independent(d,t,wh,'sr9')
    with patch.object(timed,'Aligned',make):
        actor=free(bare(raw),sg['board'],lag,'hold')
    require(timed.Aligned==aligned,'restore')
    r,v=timed.compare(actor,sg,raw)
    if key=='original':
        with np.load(pol/f'g{g}_hold.npz') as f:
            for k,a in v.items():np.testing.assert_array_equal(a,f[k])
    path=out/f'auto{g}_{key}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**v,delay_ticks=actor.delay,shaped=actor.shaped,walk=actor.walking)
    return dict(r,group=g,key=key,file=path.name,sha256=sha(path))


def run(src,raw,prev,frozen,pol,out):
    out.mkdir()
    lock=json.loads(frozen.read_text())
    old=json.loads((src/'inputs.json').read_text())['data']
    spec={'original':([1.,0.,1.,0.,0.],lock['control']),'wheel':(lock['wheel'],lock['control']),
          'selected':(lock['wheel'],lock['legs'])}
    names=['D1','D2','D1R','D2R',*[q for q in old if q.startswith('C')]]
    write(out/'plan.json',dict(version=sha(Path(__file__)),frozen=sha(frozen),history=sha(src/'inputs.json'),
       clock=sha(pol/'freeze.json'),cases=names,configs=spec,tip_deg=45,start_ms=-200,stop_after_ms=1500))
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(autonomous,[(raw,pol,out,g,k,*p) for g in (1,2) for k,p in spec.items()]))
        write(out/'policy.json',results)
        for r in results:print('policy',r['group'],r['key'],r['pass_count'],r['yaw_rmse_deg'],r['worst_wheel_rmse'],flush=True)
        values=list(pool.map(motion,[(src,raw,prev,old,out,k,n,*p) for n in names for k,p in spec.items()]))
    csv_out(out/'连续积分.csv',[r[0] for r in values])
    csv_out(out/'前段对照.csv',[v for r in values for v in r[1]])
    for r,metrics in values:
        print(r['name'],r['key'],r['tip_s'],[(round(x['yaw'],3),round(x['speed'],3)) for x in metrics if x['until']==1])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
