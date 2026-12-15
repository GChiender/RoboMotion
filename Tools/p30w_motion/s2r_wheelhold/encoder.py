"""Reproduce four frozen lateral SR9 runs, then change observation only."""
from pathlib import Path
from unittest.mock import patch
import sys
import json
import numpy as np
from s2r_station.lateral_math import held,compare
from .encoder_feedback import (fit,batch,summary,historical,HERE,REF,WH,NAMES,TRAIN,sim,lat,MS,sha,real,
                               require,angular_windows,fingerprint,rms)
from .encoder_math import bracket,average

PIN='36f58168fd1ad60da2aa99af0b673a1f36318f12e1725720f0705c59977545d2'
TAPS=(1,3,5,11,21,41,81)


def project(name,c,scale,standards,filters,ranges,phases):
    a=c['a'];on=c['on'];enter=c['enter']
    with patch.object(lat,'HERE',HERE):
        m,prior,silent=lat.predict(name,c['r'],a)
    base=standards['全段.csv'][name]
    require(fingerprint(m['history'])==base['state_sha'] and fingerprint(m['mit'])==base['mit_sha']
            and fingerprint(silent['history'])==base['silent_sha'] and prior<on-2600*MS,'unmatched SR9')
    indices=[list(a['names']).index(w) for w in WH]
    v=m['history'][:,26:][:,indices]
    steps=a['t'][0]+np.arange(len(v))*sim.STEP
    k=c['keep']
    t=c['t'][k]
    y=c['v'][k]
    sampled=held(steps,v,t,sim.STEP)
    real_edge=bracket(t,y,on,enter)
    same=bracket(t,sampled,on,enter)
    reference=standards['响应.csv'][name]
    for key,z in [('real',real_edge),('same',same)]:
        require(z['status']=='observed' and all(z[f]==float(reference[key+'_'+f]) for f in ('lo_ms','hi_ms','confirm_ms')),'edge changed')
    for j in [None,0,1,2,3]:
        sel=slice(None) if j is None else slice(j,None,4)
        pred=bracket(steps[sel],v[sel],on,enter)
        phases.append(dict(clip=name,clock='native' if j is None else '2ms',phase_ms='' if j is None else j*.5,
                           edge_ms=pred.get('hi_ms'),status=pred['status'],same_ms=same['hi_ms'],real_ms=real_edge['hi_ms']))
    for units in [0,.5,1,4]:
        eps=units*scale
        earliest=bracket(t,y,on,enter,eps)
        latest=bracket(t,sampled,on,enter,-eps)
        lower,upper,err,tag=compare(earliest,latest)
        ranges.append(dict(clip=name,steps=units,delta_per_channel=eps,earliest_real_lo=earliest.get('lo_ms'),
                           earliest_real_hi=earliest.get('hi_ms'),latest_sim_lo=latest.get('lo_ms'),
                           latest_sim_hi=latest.get('hi_ms'),real_status=earliest['status'],sim_status=latest['status'],
                           closest_signed_ms=upper,both_screen=tag))
    early=(t>=on)&(t<enter)
    late=(t>=on+400*MS)&(t<c['off']-100*MS)
    for n in [0,*TAPS]:
        u=sampled if n==0 else np.rint(average(sampled,n)/scale)*scale
        pred=bracket(t[80:],u[80:],on,enter)
        low,high,error,tag=compare(real_edge,pred)
        filters.append(dict(clip=name,taps=n,quantized=int(n!=0),nominal_center_delay_ms=max(0,n-1),
            real_ms=real_edge['hi_ms'],sim_ms=pred.get('hi_ms'),status=pred['status'],error_ms=error,
            lo_ms=low,hi_ms=high,screen=tag,
            early_rmse=rms(y[early]-u[early]),motion_rmse=rms(y[late]-u[late]),
            min_period_ms=np.diff(t).min()/MS,max_period_ms=np.diff(t).max()/MS))
    return len(v)*2


def main(out):
    require(out.is_dir() and not any(out.iterdir()),'fresh work area required')
    fit(out/'开发冻结.json')
    require(sha(out/'开发冻结.json')==sha(HERE/'开发冻结.json')==PIN,'calibration changed')
    frozen=json.loads((out/'开发冻结.json').read_text())
    clips,raw=batch(NAMES)
    refs={k:{r['clip']:r for r in real.load_rows(lat.HERE/'正式'/k) if
             r['lead_cutoff_ms']=='2620' and r.get('channel','wheels')=='wheels'} for k in REF}
    sig=[];sweep=[];filters=[];ranges=[];phases=[];variable=[];steps=0
    for name in NAMES:
        c=clips[name]
        summary(name,c,frozen,sig,sweep)
        k=c['keep']
        for i,axis in enumerate(WH):
            d=angular_windows(c['t'][k],c['q'][k,i],c['v'][k,i],range(-80,81))
            for lag,(n,err,ms,energy) in d.items():
                variable.append(dict(clip=name,axis=axis,shift=lag,shift_ms=ms,windows=n,velocity_rmse=err,rms_q_rate=energy))
        steps+=project(name,c,frozen['step'],refs,filters,ranges,phases)
        print(name,'checked',steps,flush=True)
    data=historical(out)
    for file,rows in [('角度与静立',sig),('反馈关系',sweep),('C角速',variable),('量化边界',ranges),('均值滤波',filters),('相位',phases)]:
        real.table(out/(file+'.csv'),rows)
    real.save(out/'来源.json',dict(sources=raw,d12=data,device=lat.src.DEVICE,urdf=lat.src.SHA,
             pulse_and_marker=lat.PINS,reference=REF,calibration=PIN,physics_steps=steps,
             post_init_injections=0,independent_field=False,development=TRAIN,review=NAMES[2:],offline=True))

if __name__=='__main__':main(Path(sys.argv[1]))
