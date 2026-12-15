"""Evaluate frozen predictions on original board clocks. No measurements enter rollouts."""
from pathlib import Path
import json,sys
import numpy as np
from . import brake_sim as sim
from .brake_sim import PLANS,BASE,FIELDS,RMS,NEED,TOL,q,p,b,e,g,c

def rank(rows):
    NEED(all(r.get('case') in q.TRAIN and r.get('mode') in PLANS for r in rows),'development only')
    lookup={(r['case'],r['mode']):r for r in rows}
    NEED(len(rows)==len(lookup) and set(lookup)=={(k,m)for k in q.TRAIN for m in PLANS},'development only')
    report=[]
    for mode in PLANS:
        ratios=np.array([[lookup[k,mode][f]/lookup[k,BASE][f]for f in FIELDS] for k in q.TRAIN])
        NEED(np.isfinite(ratios).all() and (ratios>=0).all(),'invalid comparison')
        mean=ratios.mean(axis=0)
        report.append(dict(mode=mode,**dict(zip(FIELDS,mean)),score=mean.mean(),eligible=int(mean.max()<=1.05)))
    winner=[min([r for r in report if r['eligible']>=limit],key=lambda r:r['score'])['mode'] for limit in (1,0)]
    return winner,report


def frame_error(dense,t,truth,cols):
    return g.sample(p.td,dense[:,cols],t)-truth


def group(k,z,real,ref,imu,mode):
    dense=z[mode+'_dense']
    cmd=z[mode+'_commands']
    H,ti,gyro,tj,state=real
    names=z['axes']
    ti=ti[1:]
    NEED(len(tj)==100 and len(ti)==40 and (ti>0).all() and (tj>0).all(),'coverage')
    cmd_error=cmd-ref
    pos=frame_error(dense,tj,state,np.r_[10:22,38:42])
    gyro_error=frame_error(dense,ti,gyro,slice(7,10))
    grav=g.sample(p.td,np.array([b.gravity(v) for v in dense[:,3:7]]),ti)
    measured=np.array([b.gravity(r[[9,6,7,8]]/np.linalg.norm(r[6:10])) for r in imu])
    grav/=np.linalg.norm(grav,axis=1)[:,None]
    tilt=np.rad2deg(np.arccos(np.clip((grav*measured).sum(1),-1,1)))
    predH=z[mode+'_H']
    closure=np.max(abs((predH[1:]-predH[0]).sum(1)-z[mode+'_loads'][:,:,2:].sum((1,2)).cumsum()*.0005))
    NEED(closure<.003 and np.isfinite(dense).all(),'conservation')
    impulse={}
    for n,ms in ((4,20),(12,60)):
        delta=(g.sample(p.td,predH,np.array([real[1][n]-real[1][0]]))[0]-predH[0]).sum()
        impulse['gap'+str(ms)]=abs(delta-(H[n]-H[0]).sum())
    basic=dict(case=k,mode=mode)
    hit=(abs(cmd_error)<=TOL).all((1,2))
    series=dict(**basic,mit=RMS(cmd_error[1:,:12,0]),mit_wheel=RMS(cmd_error[1:,12:,2]),first=int(hit[0]),
                later=int(hit[1:].sum()),tilt_deg=RMS(tilt),peak_deg=max(tilt),closure=closure,
                clipped=int(z[mode+'_clip']),**impulse,**p.score.metric(gyro_error,pos))
    axes=[];windows=[];ticks=[]
    for label,left,right in [('first',0,20),('early',20,80),('late',80,200),('all',0,200)]:
        jt=(tj>left*q.MS)&(tj<=right*q.MS)
        it=(ti>left*q.MS)&(ti<=right*q.MS)
        sl=slice(left//20,right//20)
        diff=cmd_error[sl]
        items=dict(**basic,band=label,n_state=int(jt.sum()),n_imu=int(it.sum()),n_mit=len(diff))
        windows.append(dict(**items,mit=RMS(diff[:,:12,0]),mit_wheel=RMS(diff[:,12:,2]),hits=int(hit[sl].sum()),
                tilt_deg=RMS(tilt[it]),peak_deg=max(tilt[it]),**p.score.metric(gyro_error[it],pos[jt])))
        for i,x in enumerate([*pos[jt].T,*gyro_error[it].T]):
            one=dict(**items,axis=list(names)[i] if i<16 else ('wx','wy','wz')[i-16],
                     unit='rad' if i<12 else 'rad/s',rmse=RMS(x),peak=abs(x).max(),bias=x.mean(),
                     passed=int(RMS(x)<=(.02 if i<12 else .15 if i<16 else .05)))
            if i<16:
                one.update({'mit_'+f:RMS(v) for f,v in zip(('q','dq','ff','kp','kd','limit'),diff[:,i].T)})
                one['mit_hits']=int((abs(diff[:,i])<=TOL).all(1).sum())
            axes.append(one)
    for i in range(10):
        d=cmd_error[i]
        ticks.append(dict(**basic,tick=i+1,hit=int(hit[i]),mit=RMS(d[:12,0]),mit_peak=abs(d[:12,0]).max(),wheel=RMS(d[12:,2])))
    return series,axes,windows,ticks


def evaluate(main,old,out,label):
    cases=q.TRAIN if label=='dev' else q.REVIEW
    folder=out/label
    info=json.loads((folder/'截断.json').read_text())
    rows=[];axes=[];windows=[];ticks=[];lag=[]
    eng=p.s.world()
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        file=folder/(k+'.npz')
        NEED(e.sha(file)==next(entry for entry in info['jobs'] if entry['case']==k)['sha'],'corrupt')
        with np.load(file) as z:
            at=r['target_board_ns'][j]
            NEED(at==z['at'],'time')
            ref=r['target'][q.ids(r,j)][:,order,:6]
            real=p.truth(r,at,order,eng.world,z['par'])
            it=r['imu_board_ns'];imu=r['imu'][(it>at)&(it<=at+200*q.MS)]
            for a,name in enumerate(z['axes']):
                for d,err in enumerate(z['err'][:,a]):
                    lag.append(dict(case=k,axis=name,lag_ms=d/2,chosen=int(z['lag'][a]==d),report_rmse=err))
            for mode in PLANS:
                s,a,w,t=group(k,z,real,ref,imu,mode)
                rows.append(s);axes.extend(a);windows.extend(w);ticks.extend(t)
    if label=='dev':
        best,report=rank(rows)
        e.table(folder/'候选.csv',report)
        e.write(out/'冻结.json',dict(best=best,report=e.sha(folder/'候选.csv'),setup=e.sha(folder/'截断.json'),
                    score=e.sha(Path(__file__)),fields=FIELDS))
        print('development',best)
    else:
        best=frozen(out)
    means=[]
    for mode in PLANS:
        sub=[r for r in rows if r['mode']==mode]
        keys=[key for key in sub[0]if key not in ('mode','case','first','later')]
        means.append(dict(mode=mode,first=sum(r['first'] for r in sub),later=sum(r['later'] for r in sub),
                          **{key:np.mean([r[key]for r in sub]) for key in keys}))
        if mode in [BASE,*best]:
            print(label,mode,*[round(means[-1][f],6)for f in (*FIELDS,'gap20','gap60')],means[-1]['first'],means[-1]['later'])
    for f,records in [('总表',means),('误差',rows),('逐轴',axes),('分段',windows),('指令',ticks),('力矩',lag)]:
        e.table(folder/(f+'.csv'),records)


def frozen(folder):
    z=json.loads((folder/'冻结.json').read_text())
    NEED(z['report']==e.sha(folder/'dev/候选.csv') and z['setup']==e.sha(folder/'dev/截断.json')
         and z['score']==e.sha(Path(__file__)) and all(k in PLANS for k in z['best']),'selection drift')
    return z['best']


if __name__=='__main__':
    o,main,old,out=map(Path,sys.argv[1:5])
    stage=sys.argv[5]
    if stage=='review':
        frozen(out)
        sim.forward(o,main,old,out/stage,stage)
    evaluate(main,old,out,stage)
