"""Audit reported effort. No simulated or real control output."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_sweep.clock_review import table
from .drive_read import HERE,NAMES,sha,free,read,DEVICE,SHA,PAD,PINS
from .drive_math import LEG,AXES,RATIO,MS,fit,rms,require,index,components,holds

def identify(dev):
    require(tuple(r['key'] for r in dev)==tuple(free.DEV),'training restriction')
    rows=[]
    for skip in ('all',*free.DEV):
        for label,mask in AXES.items():
            p,z,e,w=(np.concatenate([r[k][:,mask] for r in dev if r['key']!=skip]) for k in ('p','z','e','w'))
            gain=float((e*p).sum()/(p*p).sum())
            g,h=fit(p,z,e)
            a,b,c=fit(p,z,e,w)
            rows.append(dict(omitted=skip,group_id=label,n=e.size,scale=gain,g=g,h=h,h_per_g=h/g,
                gp=a,hp=b,jp=c,velocity_ratio=b/a,command_ratio=c/a))
    return rows

def verify_lock(out):
    lock=json.loads((out/'冻结.json').read_text())
    require(lock['fit']==sha(out/'系数.csv') and lock['pins']==pins(),'selection')
    return lock['selected']

def pins():
    files=[HERE/'plan.md',Path(free.__file__),*sorted(Path(__file__).parent.glob('drive*.py'))]
    return {p.name:sha(p) for p in files}

def coeff(sel,k):
    return np.where(LEG,sel['leg'][k],sel['wheel'][k])

def variants(r,sel):
    p,z,w=(r[k] for k in ('p','z','w'))
    g,h,a,b,c=(coeff(sel,k) for k in ('g','h','gp','hp','jp'))
    x,t,u,v=(r[k] for k in ('x','t','u','v'))
    now=index(x,t,0)
    def predict(k):
        return RATIO*components(u[k],r['q'],v,r['old'])[0]
    return dict(latest=predict(now),three=predict(now-3),nominal=RATIO*p,scale=coeff(sel,'scale')*p,
      difference=g*p+h*z,shifted=g*p+h*r['shifted'],extended=a*p+b*z+c*w)

def sweep(r,sel):
    x,t,u=(r[k] for k in ('x','t','u'))
    out=[]
    for n in range(21):
        ids=index(x,t,n*MS//2)
        p,z=components(u[ids],r['q'],r['v'],r['old'])
        pred=coeff(sel,'g')*p+coeff(sel,'h')*z
        for group,mask in AXES.items():
            out.append(dict(series=r['key'],group_id=group,lag_ms=n*.5,age_ms=np.median(t-x[ids])/MS,
                frames=len(t),same_5ms=np.sum(ids==r['k']),effective_change=np.sum(np.any(p[:,mask]!=r['p'][:,mask],axis=1)),
                nominal=rms((RATIO*p-r['e'])[:,mask]),difference=rms((pred-r['e'])[:,mask])))
    return out

def wheel_control(r,results):
    t,x,u=(r[z] for z in ('t','x','u'))
    k=index(x,t,5500000)
    old=index(x,r['t0'][63:-1],5500000)
    use=(r['groups']['walk']&np.all(u[k][:,~LEG,4]==3,axis=1)&np.all(u[old][:,~LEG,4]==3,axis=1))
    require(use.sum()>0 and not np.any(u[k[use]][:,~LEG,2]),'walking wheel law')
    speed=u[k][:,~LEG,1]
    delta=speed-u[old][:,~LEG,1]
    v=r['v'][:,~LEG]
    truth=r['e'][use][:,~LEG]
    control=1.5*(speed-v-.25*delta)-.5*(v-r['old'][:,~LEG])
    return dict(series=r['key'],frames=use.sum(),prior_55=rms((1.5*(speed-v))[use]-truth),
                ramp_55=rms(control[use]-truth),**{k:rms(v[use][:,~LEG]-truth) for k,v in results.items()})

def velocity(r,sel):
    """A past interval mean and an effort-derived proxy are distinct tests."""
    state=r['state']
    t=r['t0']
    g,h=(coeff(sel,k) for k in ('g','h'))
    v=r['v'];diff=v-r['old'];q=r['q']
    alt=v+(h/g)*diff
    implied=v+(r['p']-r['e']/g)/r['u'][r['k'],:,4]
    out=[]
    for j,name in enumerate(NAMES):
        row=dict(series=r['key'],axis=name,clipped=int(np.sum(abs(q[:,j])>=12.499)),
            sensor_rms=rms(v[:,j]),difference_rms=rms(diff[:,j]),
            demand_speed_error=rms((implied-v)[:,j]),corrected_speed_error=rms((implied-alt)[:,j]))
        if np.max(abs(state[:,j,0]))<12.499:
            for m in (2,3):
                average=(q[:,j]-state[64-m:-m,j,0])/((t[64:]-t[64-m:-m])*1e-9)
                row['v'+str(m)]=rms(v[:,j]-average)
                row['corrected'+str(m)]=rms(alt[:,j]-average)
        out.append(row)
    return out

def evaluate(r,sel,axis,group):
    predictions=variants(r,sel)
    e=r['e']
    runs=holds(r['state'][:,:,:3])
    prior=runs[63:-1]
    repeat=(runs[64:]>1)&(abs(r['v'])>np.where(LEG,.05,.03))
    changed=(prior>1)&~(runs[64:]>1)
    delta={k:x-e for k,x in predictions.items()}
    delta['adjusted']=delta['extended']+coeff(sel,'hp')*r['z']*(1/prior-1)
    t=r['t']
    for phase,take in dict(total=np.ones(len(t),bool),**r['groups']).items():
        require(np.any(take),'empty phase')
        ti=t[take]
        y=e[take]
        dv={k:v[take] for k,v in delta.items()}
        for label,m in AXES.items():
            common=dict(series=r['key'],phase=phase,group_id=label,frames=len(y))
            scaled=dv['difference'][:,m]
            worst=np.unravel_index(abs(scaled).argmax(),scaled.shape)
            group.append(dict(**common,n=len(y)*m.sum(),observed=rms(y[:,m]),**{k:rms(v[:,m]) for k,v in dv.items()},
                moving_repeat=repeat[take][:,m].sum(),resumed=changed[take][:,m].sum(),
                nominal_peak=abs(dv['nominal'][:,m]).max(),extended_peak=abs(dv['extended'][:,m]).max(),
                adjusted_peak=abs(dv['adjusted'][:,m]).max(),prior_count=prior[take][:,m][worst],
                peak_axis=NAMES[np.flatnonzero(m)[worst[1]]],peak_ns=ti[worst[0]],peak=abs(scaled[worst]),
                bias=scaled.mean(),abs95=np.percentile(abs(scaled),95)))
            for j in np.flatnonzero(m):
                signed=dv['difference'][:,j]
                axis.append(dict(**common,axis=NAMES[j],observed=rms(y[:,j]),**{k:rms(v[:,j]) for k,v in dv.items()},
                    moving_repeat=repeat[take][:,j].sum(),resumed=changed[take][:,j].sum(),
                    nominal_peak=abs(dv['nominal'][:,j]).max(),extended_peak=abs(dv['extended'][:,j]).max(),
                    adjusted_peak=abs(dv['adjusted'][:,j]).max(),prior_count=prior[take][:,j][abs(signed).argmax()],
                    peak_ns=ti[abs(signed).argmax()],peak=abs(signed).max(),bias=signed.mean(),
                    abs95=np.percentile(abs(signed),95)))
    return wheel_control(r,predictions)

def main(out):
    out.mkdir()
    dev=list(read(True))
    rows=identify(dev)
    table(out,'系数',rows)
    locked=dict(device=DEVICE,urdf_sha=SHA,session='C',test='historical D',independent=False,lag_ms=5,
            pins=pins(),main_clip=PINS[PAD],training=[r['summary']['source_sha'] for r in dev],fit=sha(out/'系数.csv'),
            selected={r['group_id']:r for r in rows if r['omitted']=='all'})
    with (out/'冻结.json').open('x') as f:json.dump(locked,f,ensure_ascii=False,indent=2,allow_nan=False)
    sel=verify_lock(out)
    print('C frozen',sha(out/'冻结.json'),sel,flush=True)
    axis=[];group=[];vel=[];timing=[];wheels=[];metadata=[]
    for r in [*dev,*read(False)]:
        metadata.append(r['summary'])
        wheels.append(evaluate(r,sel,axis,group))
        vel.extend(velocity(r,sel))
        timing.extend(sweep(r,sel))
    require(verify_lock(out)==sel and [len(z) for z in [axis,group,vel,timing,wheels,metadata]]==[400,50,80,210,5,5],'outputs')
    for key,values in [('逐轴',axis),('分组',group),('速度',vel),('时序',timing),('旧式',wheels),('来源',metadata)]:
        table(out,key,values)
    print('historical audit',sum(r['states'] for r in metadata))
if __name__=='__main__':main(Path(sys.argv[1]))
