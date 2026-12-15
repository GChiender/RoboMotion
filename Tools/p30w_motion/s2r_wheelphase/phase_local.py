"""Prior mismatches and matched wheel cycle intervention windows, diagnostic only."""
import numpy as np
from s2r_hipphase.gait_math import grid,modes
from s2r_hipphase.plant_run import dr,AXES,replay,STEP,digest
from s2r_hipphase.plant_math import arm_tape
from s2r_hipphase.score import slots
from .phase_math import MS,crossing,preceding,shift_wheels

def prefix(rows,key,jt,s,mt,m,tick,mit,k,h,clock,stamp):
    sel=(jt>=stamp-120*MS)&(jt<=stamp+120*MS)
    jt0=jt[sel]
    y=grid(clock,h,jt0,STEP)
    df=np.column_stack((y[:,10:22]-s[sel,:12,0],y[:,38:]-s[sel,12:,1]))
    i=slots(mt,tick[k])
    use=(mt[i]>=stamp-120*MS)&(mt[i]<=stamp+120*MS)
    t=mt[i[use]];d=mit[k[use]]-m[i[use],:,:6]
    du=np.column_stack((d[:,:12,0],d[:,12:,1]))
    for metric,tt,err in [('MIT',t,du),('feedback',jt0,df)]:
        j=tt.searchsorted(stamp)
        for n,label in enumerate(AXES):
            z=preceding(tt,err[:,n],.02 if n<12 else .15,stamp)
            rows['切换前'].append(dict(**key,signal=metric,axis=label,prior_ms=(tt[j-1]-stamp)/MS,
                    before=err[j-1,n],after=err[j,n],sample_ms=(tt[j]-stamp)/MS,
                    begins_ms=(z-stamp)/MS if z is not None else None,cut=int(z==tt[0])))

def rms(d):return float(np.sqrt(np.mean(d*d)))
def local(rows,key,jt,s,mt,m,r,w,ids,on,off):
    if key['kind']!='lateral':return
    imu_t=r['raw_imu_send_ns']
    center=modes(grid(jt,s[:,12:,1],np.arange(on,off,5*MS),4*MS))[:,3].mean()
    for event in rows['过零']:
        if event['channel']!='wheel' or event['real_ms'] is None:continue
        peak=on+event['real_ms']*MS
        rel=np.arange(-100,101,5)
        clock=peak+rel*MS
        raw=modes(grid(jt,s[:,12:,1],clock,4*MS))[:,3]-center
        count,real=crossing(rel,raw)
        for age in [120,200]:
            i=imu_t.searchsorted(peak-age*MS,'right')-1
            b=imu_t[i]
            k=jt.searchsorted(b,'right')-1
            assert on<=b and 0<=peak-age*MS-b<=10*MS and 0<=b-jt[k]<=4*MS
            init,_=dr.s.initialize(w,ids,r['raw_imu'][i],s[k,:,0],s[k,:,1],1)
            g=np.arange(b,peak+101*MS,STEP)
            used=(jt>=peak-40*MS)&(jt<peak+40*MS)
            usei=(imu_t>=peak-40*MS)&(imu_t<peak+40*MS)
            for delay,arm in [(0,'record'),(5.5,'wheel55'),(10,None)]:
                u=arm_tape(arm,b,g,mt,m[:,:,:6],None,None) if arm else shift_wheels(g,base,mt,m[:,:,:6],10*MS)
                if not delay:base=u
                else:np.testing.assert_array_equal(u,shift_wheels(g,base,mt,m[:,:,:6],int(delay*MS)))
                x,tau=replay(w,init,u)
                sim=modes(grid(g,x[:,38:],clock,STEP))[:,3]-center
                number,pred=crossing(rel,sim)
                y=grid(g,x,jt[used],STEP)
                z=grid(g,x,imu_t[usei],STEP)
                delta=None if pred is None or real is None else pred-real
                rows['局部重播' if arm else '延时敏感性'].append(dict(**key,ordinal=event['ordinal'],event_ns=peak,age_ms=age,
                  wheel_delay_ms=delay,imu_ns=b,joint_ns=jt[k],inside=int(clock[-1]<off),offset=center,
                  actual_events=count,pred_events=number,actual_ms=real,pred_ms=pred,error_ms=delta,
                  wheel=rms(y[:,38:]-s[used,12:,1]),leg=rms(y[:,10:22]-s[used,:12,0]),
                  hip=rms(y[:,10:14]-s[used,:4,0]),gyro=rms(z[:,7:10]-r['raw_imu'][usei,3:6]),
                  commands=digest(u),result=digest(x,tau)))
