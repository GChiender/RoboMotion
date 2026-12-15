from .branch import *
from .real_source import cases,plant,asof,STEP,M
from .real_math import yaw_delta
from .real_run import digest,rms
from s2r_obstruction.review import dump
from functools import partial
from tempfile import TemporaryDirectory
REAL=HERE.parent/'real/正式'
def produce(data,arm):
    key0,r,a,perm,rows,_=data
    cfg=ARMS[arm]
    obj=plant.sim.phase.policy_closed.Instrument
    native=obj.step
    was=False;origin=None;switches=[]
    def update(self,*args):
        nonlocal was,origin
        runner=self.runner
        i=len(runner.targets)
        walking=bool(runner.walking[i])
        target=native(self,*args)
        if walking:origin=None
        elif was:
            origin=(i,runner.targets[i-1].copy())
            switches.append((i,int(runner.ticks[i])))
        was=walking
        if origin is None:return target
        start,prior=origin
        require((target[-4:,4]==5).all() and (i-start)%2==0,'unexpected update')
        return change(target,prior,(i-start)//2,*cfg)
    with patch.object(plant,'TemporaryDirectory',partial(TemporaryDirectory,dir=HERE)),patch.object(obj,'step',update):
        z,_,seed=plant.predict(key0,r,a,set())
    require(seed<a['t'][0] and not z['events'].reshape(-1,6)[:,4].any(),'feedback')
    return z,switches

def run_one(data):
    name,r,a,perm,rows,_=data
    meta={x['clip']:x for x in read(REAL/'事件.csv')}
    events=[meta[k] for k,_ in rows]
    results=[];axis=[];traces={}
    for arm in ('factory','original','blend','both'):
        z,switches=produce(data,arm)
        h=z['history'];u=z['mit']
        clk=a['t'][0]+np.arange(len(h))*STEP
        if arm=='factory':
            require(all(e['forecast']==digest(h,u) for e in events),'reference mismatch')
            base=z;prior=switches
        else:
            require(prior==switches and prior,'edge')
            i,t0=prior[0]
            require(np.array_equal(u[:i],base['mit'][:i]) and np.array_equal(h[clk<=t0],base['history'][clk<=t0]),'changed before stop')
        for e in events:
            b=int(e['brake'])
            start=int(e['sim_brake'])
            require(start in [t0 for i,t0 in switches],'missed brake')
            x=arm+'_'+e['clip']
            tag=dict(clip=e['clip'],session=e['session'],kind=e['kind'],arm=arm)
            samples=[]
            for clock in ('send_ns','raw_imu_send_ns','raw_target_send_ns'):
                t=r[clock]
                ix=slice(*t.searchsorted([b,b+150*M]))
                samples.append((ix,t[ix]))
            (sj,t),(sg,g),(su,v)=samples
            xj=asof(clk,h,t,STEP)
            xg=asof(clk,h,g,STEP)
            xu=asof(z['tick'],u,v,10*M)
            measured=r['raw_imu'][sg,6:10]
            names=tuple(a['names'])
            diff=[]
            for k,n,clock,obs,pred in [
                ('leg',names[:12],t,r['q'][sj][:,perm[:12]],xj[:,10:22]),
                ('wheel',names[12:],t,r['dq'][sj][:,perm[12:]],xj[:,38:]),
                ('gyro',('wx','wy','wz'),g,r['raw_imu'][sg,3:6],xg[:,7:10]),
                ('target',names[:12],v,r['raw_target'][su][:,perm[:12],0],xu[:,:12,0])]:
                error=pred-obs
                diff.append(rms(error))
                traces[x+'_'+k]=np.c_[(clock-b)/M,obs,pred]
                for j,label in enumerate(n):
                    axis.append(dict(**tag,signal=k,axis=label,rmse=rms(error[:,j]),bias=error[:,j].mean(),
                         count=len(clock),max_abs=abs(error[:,j]).max()))
            actual=yaw_delta(measured);forecast=yaw_delta(xg[:,[4,5,6,3]])
            results.append(dict(**tag,leg=diff[0],wheel=diff[1],gyro=diff[2],target=diff[3],
                yaw=abs(forecast-actual),measured_deg=actual,forecast_deg=forecast,
                switch_error_ms=(start-b)/M,trace=digest(h,u)))
    return results,axis,traces

def run(dest,n):
    dest.mkdir()
    rows=[];axes=[];streams={}
    # Only keys cross the worker boundary. Large raw arrays remain shared with fork.
    global inputs
    inputs=list(cases())
    import multiprocessing as mp
    with ProcessPoolExecutor(n,mp_context=mp.get_context('fork')) as pool:
        for r,a,s in pool.map(compute,range(len(inputs))):
            rows.extend(r);axes.extend(a);streams.update(s)
            print(r[0]['clip'],len(r),flush=True)
    require(len(rows)==48 and len(axes)==1488,'scope')
    agg=[]
    for group in ('all','C','D','lateral','mixed','forward','yaw'):
        for arm in ('factory','original','blend','both'):
            rr=[r for r in rows if r['arm']==arm and group in ('all',r['kind'],r['session'])]
            tag=dict(cohort=group,arm=arm,n=len(rr))
            for field in ('leg','wheel','gyro','target','yaw'):
                tag[field]=np.mean([v[field] for v in rr])
            agg.append(tag)
    dump(dest/'实测对照.csv',rows);dump(dest/'分轴.csv',axes);dump(dest/'整段.csv',agg)
    np.savez_compressed(dest/'实测轨迹.npz',**streams)
def compute(i):return run_one(inputs[i])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
