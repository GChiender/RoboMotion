"""Post-hoc scores. No sensor history is passed back to the physics worker."""
import numpy as np
from s2r_floorframe.turn_run import ref,MS,STEP,angle,yaw,sample,compare,need
from .long_math import direction,onset,measurements
AXES=ref.LEGS
JOINTS=('hip','thigh','calf','speed')
GROUPS=(*JOINTS,'gyro','tilt','yaw','roll','pitch')
CUTS=(40,120,240,480,1000,2000)

def metric(label,grid,y,stream,velocity,contact):
    jt,j,it,imu,_,_=stream
    b=int(grid[0]);end=b+len(grid)*STEP
    span=(end-b)//MS
    ii,ik=sample(it,b,end,grid)
    ji,jk=sample(jt,b,end,grid)
    observed=ref.vertical(imu[ii,6:])
    pred=ref.vertical(y[ik][:,[4,5,6,3]])
    z=np.clip(np.sum(pred*observed,1),-1,1)
    tilt=np.degrees(np.arccos(z))
    pitch=angle(direction(pred),direction(observed))
    yaw_delta=angle(yaw(y[ik][:,[4,5,6,3]]),yaw(imu[ii,6:]))
    delta=np.c_[y[jk,10:22]-j[ji,:12,0],y[jk,38:42]-j[ji,12:,1]]
    gyro=y[ik,7:10]-imu[ii,3:6]
    clock=it[ii]
    legs=jt[ji]
    errors=[(grp,side,legs,delta[:,4*a+i],.15 if a==3 else .02,4)
            for a,grp in enumerate(JOINTS) for i,side in enumerate(AXES)]
    errors.extend(('gyro',axis,clock,v,.05,10) for axis,v in zip('xyz',gyro.T))
    errors.extend([('tilt','up',clock,tilt,1.,10),('yaw','z',clock,yaw_delta,1.,10),
                   ('roll','x',clock,pitch[:,0],1.,10),('pitch','y',clock,pitch[:,1],1.,10)])
    episodes=[]
    waves={k:[] for k in GROUPS}
    for grp,side,t,err,threshold,limit in errors:
        wave=measurements(t,err,b,limit,span)
        waves[grp].append(wave)
        for scale in ([.5,1.,1.5] if label['mode']=='off' else [1.]):
            h=threshold*scale
            onset_bin,held=onset(t,err,b,h,limit,span)
            episodes.append(dict(**label,signal=grp,axis=side,scale=scale,limit=h,first_bin_ms=onset_bin,
                        persistent_ms=held,violations=int(sum(wave>h)),bins=len(wave)))
    waves={k:np.max(v,axis=0) for k,v in waves.items()}
    bins=span//40
    seg=[]
    for a in range(bins):
        mask=(clock>=b+40*a*MS)&(clock<b+40*(a+1)*MS)
        seg.append(dict(**label,ms0=a*40,**{k:v[a] for k,v in waves.items()},
                roll_bias=pitch[mask,0].mean(),pitch_bias=pitch[mask,1].mean(),
                yaw_bias=yaw_delta[mask].mean(),contact_n=int(sum(contact[80*a:80*(a+1)]))))
    def max_degrees(normals):return float(np.degrees(np.arccos(np.clip(normals[:,2].min(),-1,1))))
    extra=dict(peak_real=max_degrees(observed),peak_model=max_degrees(pred),
               peak_tilt_error=tilt.max(),peak_pitch_error=max(abs(pitch[:,1])),
               peak_roll_error=max(abs(pitch[:,0])))
    for h in (3,10,30):
        extra[f'tilt{h}_ms']=onset(clock,tilt,b,h,10,span)[1]
    for grp in GROUPS:
        for what,field in [('bin','first_bin_ms'),('held','persistent_ms')]:
            hits=[(r[field],r['axis']) for r in episodes
                  if r['signal']==grp and r['scale']==1 and r[field] is not None]
            first=min(hits)[0] if hits else None
            ax='|'.join(a for m,a in hits if m==first)
            extra[f'{grp}_{what}_ms']=first
            extra[f'{grp}_{what}_axis']=ax
    scores=compare(label,stream,grid,y,velocity,(*CUTS,span))
    for idx,r in enumerate(scores):
        r['horizon']='full' if idx==len(CUTS) else str(r['ms'])
        sel=clock<b+r['ms']*MS
        r.update(roll_rms=ref.rms(pitch[sel,0]),pitch_rms=ref.rms(pitch[sel,1]))
    need(np.isclose(ref.rms(tilt),scores[-1]['tilt']),'native clock')
    return scores,episodes,seg,extra
