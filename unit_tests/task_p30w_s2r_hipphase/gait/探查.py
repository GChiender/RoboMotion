from pathlib import Path
from unittest.mock import patch
from s2r_rebound import real_source as src,real_run
from s2r_hipphase.gait_math import modes
import numpy as np,json,csv
src.HERE=Path(__file__).resolve().parent
root=src.HERE
past=root.parents[1]/'task_p30w_s2r_rebound/real/正式/事件.csv'
meta={r['clip']:r for r in csv.DictReader(past.open(encoding='utf-8-sig'))}
for job in src.cases():
    c,r,a,perm,rows,files=job
    if c=='D1':break
    (e,),z,_=src.forecast(job)
    assert meta[c]['forecast']==real_run.digest(z['history'],z['mit'])
    m=src.M
    tt=np.arange(e['on'],e['off'],5*m)
    grid=a['t'][0]+np.arange(len(z['history']))*src.STEP
    th=src.asof(grid,z['history'],tt,src.STEP)
    x=modes(src.asof(r['send_ns'],r['q'][:,perm[:4]],tt,4*m))
    y=modes(th[:,10:14])
    u=modes(src.asof(r['raw_target_send_ns'],r['raw_target'][:,perm[:4],0],tt,4*m))
    v=modes(src.asof(z['tick'],z['mit'][:,:4,0],tt,10*m))
    w=src.asof(r['raw_imu_send_ns'],r['raw_imu'][:,3:6],tt,10*m)
    g=th[:,7:10]
    print(c,len(tt),flush=True)
    print('std R S delta bias and corr')
    for l,h in [(x,y),(u,v),(w,g)]:
        print(np.round(np.c_[np.std(l,0),np.std(h,0),np.std(h-l,0),np.mean(h-l,0),[np.corrcoef(r,s)[0,1] for r,s in zip(l.T,h.T)]],3))
        fs=np.fft.rfftfreq(5000,.005)
        print('freq',*[np.round(fs[np.argmax(abs(np.fft.rfft((k-k.mean(0))*np.hanning(len(k))[:,None],5000,axis=0))[20:251,:],axis=0)+20],2) for k in [l,h]])
    np.savez(root/(c+'.npz'),x=x,y=y,u=u,v=v,w=w,g=g,t=(tt-tt[0])/m)
