"""Compare previously truncated stopping tails to longer recorded observation windows."""
import csv,json,sys
from pathlib import Path
import cv2
import numpy as np
from s2r_horizon import optic_leg as leg
from .ground_raw import source,baseline,labels,FILES,TASK,PINS,BASE,NAMES,MS,sha,require
from .ground_eyes import camera_model,frames,quality,fit,CAMS
from .ground_math import cause,rotation,angle,span
from . import ground_motion as gm
PARAMS=leg.geometry()
STAGES=(('exit300',0,3),('exit',0,5),('settle',5,10),('hold',5,25),('long',5,55))

def save(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)

def event(raw,anchor):
    t=raw['cmd_t'];u=raw['cmd']
    idx=np.flatnonzero(np.any(u!=0,1)&(t<=anchor))[-1]+1
    v=dict(se2_ns=t[idx],se2_ms=(t[idx]-anchor)/MS,prior_yaw=u[idx-1,2],
           max_yaw_cmd=np.max(abs(u[(t>=anchor-1_000*MS)&(t<=anchor),2])))
    if 'pad_t' in raw:
        p=raw['pad_t'];stick=raw['pad']
        j=np.flatnonzero(np.any(stick!=0,1)&(p<=anchor))[-1]+1
        v.update(stick_ns=p[j],stick_ms=(p[j]-anchor)/MS,last_stick=stick[j-1,2],pad_gap_ms=(p[j]-p[j-1])/MS)
    return v

def measure(raw,s,a,b,origin):
    t=raw['raw_imu_send_ns'];y=raw['raw_imu']
    jt=raw['send_ns'];p=raw['pose']
    tt=raw['raw_target_send_ns'];mit=raw['raw_target']
    limits=origin if origin is not None else a
    if cause(raw['cmd_t'],raw['cmd'],limits,b)!='ok':return dict(status='se2_or_coverage')
    try:
        ix=span(tt,limits,b,4*MS);ix=ix[tt[ix]<=b]
        jj=span(jt,limits,b,4*MS)
        ii=span(t,limits,b,10*MS)
    except ValueError:return dict(status='sensor_gap')
    if np.any(mit[ix,3::4,1]!=0) or np.any(mit[ix,3::4,4]!=5):return dict(status='new_mit')
    require(np.isfinite(mit[ix]).all() and np.isfinite(p[jj]).all() and np.isfinite(y[ii]).all(),'NaN')
    duration=(b-a)*1e-9
    j=leg.solve(jt,p,PARAMS,a,b)
    q=rotation(t,y[:,6:10],a,b)
    wz=angle(t,y[:,5],a,b)
    x=ii[(t[ii]>=a)&(t[ii]<=b)]
    md=np.max(abs(y[x,5]))
    v=dict(status='ok',duration=duration,quaternion=q,gyro=wz,peak_wz=md,
           gyro_q_rate=(wz-q)/duration,kin=j['yaw'],legs=j['leg'],wheels=j['spin'],mis_mm=j['max_mis_mm'],
           step_min_ms=np.min(np.diff(jt[jj]))/MS,max_imu_ms=np.max(np.diff(t[ii]))/MS,
           max_state_ms=np.max(np.diff(jt[jj]))/MS,max_mit_ms=np.max(np.diff(tt[ix]))/MS,
           max_wheel_ff=np.max(abs(mit[ix,3::4,2])))
    for dt,key in ((-20,'early'),(20,'late')):
        try:v[key]=angle(t,y[:,5],a+dt*MS,b+dt*MS)
        except ValueError:v[key]=None
    v.update(gm.alternative(jt,p,raw["q"],a,b,leg,PARAMS))
    if s is None:return v
    ts=s['board'];body=s['states']
    if b>ts[-1] or a<ts[0]:return v
    v['sim']=rotation(ts,body[:,[4,5,6,3]],a,b)
    m=leg.solve(ts,gm.kinematic(s,10),PARAMS,a,b)
    v.update(sim_kin=m["yaw"],sim_wheels=m["spin"],sim_legs=m["leg"],sim_mis=m["max_mis_mm"])
    v['sim_minus_q']=v['sim']-v['quaternion']
    v['sim_minus_gyro']=v['sim']-v['gyro']
    v['sim_rate_error']=v['sim_minus_q']/duration
    # Each SR9 20 ms state against latest feedback by board stamp, as in phase.read.
    k=np.flatnonzero((ts>=a)&(ts<=b))
    ix=jt.searchsorted(ts[k],'right')-1
    imu=t.searchsorted(ts[k],'right')-1
    order=np.array([list(s['order']).index(n) for n in NAMES])
    cols=10+order+16*(np.arange(16)%4==3)
    e=np.c_[body[k][:,cols]-p[ix],body[k,7:10]-y[imu,3:6]]
    axis=np.sqrt(np.mean(e*e,0))
    v.update(ticks=len(k),max_wheels=max(axis[3:16:4]),max_legs=max(axis[:16][np.arange(16)%4!=3]),
             **{n:d for n,d in zip(NAMES+['wx','wy','wz'],axis,strict=True)})
    return v

def compare(raw,ev,s,anchor,model):
    rows=[];images={};timed=[]
    edge=event(raw,anchor)
    for stage,i,j in STAGES:
        a=anchor+i*100*MS;b=anchor+j*100*MS
        timed.append(dict(event=ev,phase=stage,anchor=anchor,**edge,
            **measure(raw,s,a,b,anchor)))
    # Record SE2-to-damping change with no assumption that motors were at rest.
    a=edge['se2_ns'];b=anchor;t=raw['raw_imu_send_ns'];y=raw['raw_imu']
    timed.append(dict(event=ev,phase='braking',anchor=anchor,**edge,status='braking',
        duration=(b-a)*1e-9,gyro=angle(t,y[:,5],a,b),quaternion=rotation(t,y[:,6:10],a,b),
        sim=rotation(s['board'],s['states'][:,[4,5,6,3]],a,b)))
    for cam in CAMS:
        side=frames(ev[0],cam,anchor,anchor+5900*MS)
        for stage,i,j in STAGES:
            rows.append(read_pair(raw,ev,s,anchor,model,side,stage,i,j,images))
    return rows,timed,images

def read_pair(raw,ev,s,anchor,model,side,stage,i,j,images):
    a,b=side[i],side[j]
    v=dict(event=ev,phase=stage,camera=a['camera'],anchor=anchor,
           seq0=a['seq'],seq1=b['seq'],a=a['t'],b=b['t'],offset_ms=(a['t']-anchor)/MS)
    reason=quality(side[i:j+1])
    if reason!='ok':return dict(v,status=reason)
    v.update(measure(raw,s,a['t'],b['t'],anchor if s is not None else None))
    if v['status']=='ok':
        v.update(fit(a,b,model))
        for r in (a,b):images[r['camera'],r['board_ns']]=r
        if v['vision']!='ok':v['status']=v['vision']
    return v

def idle(raw,model):
    rows=[];images={}
    base=raw['send_ns'][0]
    for cam in CAMS:
        side=frames('D',cam,base+20_000*MS,base+445_000*MS)
        for j in range(0,len(side)-50,50):
            rows.append(read_pair(raw,'I%03d'%(j//50),None,side[j]['t'],model,side,'idle',j,j+50,images))
    return rows,images

def paired(rows):
    result=[]
    for name,stage in dict.fromkeys((r['event'],r['phase']) for r in rows):
        a,b=[r for r in rows if (r['event'],r['phase'])==(name,stage)]
        require((a['camera'],b['camera'])==CAMS,'order')
        status=next((r['status'] for r in (a,b) if r['status']!='ok'),'ok')
        x=dict(event=name,phase=stage,seq0=a['seq0'],seq1=a['seq1'],status=status)
        if status=='ok':
            x['side_difference']=abs(a['optic']-b['optic'])
            if x['side_difference']>1:x['status']='disagree'
            if max(abs(a[k]-b[k]) for k in ('a','b'))>20*MS:x['status']='unpaired'
            for k in ['duration','optic','quaternion','gyro','kin','legs','wheels','early','late','spin_q','sim','sim_kin','sim_wheels','sim_legs','sim_mis','sim_minus_q','sim_rate_error']:
                if a.get(k)!=None and b.get(k)!=None:x[k]=(a[k]+b[k])*.5
            x['offset_ms']=(a['offset_ms']+b['offset_ms'])*.5
            x['half_difference']=max([r['half_difference'] for r in (a,b) if r.get('half_difference')!=None],default=None)
            x['peak_wz']=max(a['peak_wz'],b['peak_wz'])
            for k in ('gyro','quaternion','kin','sim'):
                if k in x:x['bias_'+k]=(x[k]-x['optic'])/x['duration']
        result.append(x)
    return result

def run(out):
    model=camera_model()
    all_rows=[];anch=[];images={};proof={}
    for series in [*FILES,'D']:
        raw=source(series)
        for k in (['D1','D2'] if series=='D' else [series]):
            base=baseline(k,raw)
            with np.load(out/(k+'.npz')) as z:s=dict(z)
            np.testing.assert_array_equal(base['sim'],s['states'][:len(base['board'])])
            np.testing.assert_array_equal(base['sim_mit'],s['mit'][:len(base['sim_mit'])])
            proof[k]=[len(base['sim']),len(s['states']),len(base['sim_mit']),len(s['mit'])]
            for name,a in labels(raw,k).items():
                r,t,f=compare(raw,name,s,a,model)
                all_rows.extend(r);anch.extend(t);images.update(f)
        if series=='D':
            r,f=idle(raw,model)
            all_rows.extend(r);images.update(f)
    pairs=paired(all_rows)
    save(out/'巡检.csv',gm.patrol(leg,PARAMS,rotation))
    save(out/'轮速.csv',gm.bias(raw))
    save(out/'逐侧.csv',all_rows)
    save(out/'双路.csv',pairs)
    save(out/'板时.csv',anch)
    save(out/'影像.csv',list(images.values()))
    evidence=dict(files={str(p.relative_to(BASE)):v for p,v in PINS.items()},urdf=leg.URDF,
      sim=proof,jpeg=len(images),cv2=cv2.__version__,numpy=np.__version__,cases=len(pairs),
      digest={p.name:sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.npz','.csv')},
      code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('ground*.py'))},plan=sha(TASK/'plan.md'))
    with (out/'回执.json').open('x') as f:json.dump(evidence,f,ensure_ascii=False,indent=2)
    print(proof,len(images),len(pairs))
if __name__=='__main__':run(Path(sys.argv[1]))
