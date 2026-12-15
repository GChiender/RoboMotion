"""Centroidal yaw at the actual IMU times, with identical commands across every diagnostic branch."""
import sys,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from s2r_headstart import slip_run as s
from s2r_headstart.slip_run import (TRAIN,TEST,ABORT,COAST,AXES,NAMES,STEP,MS,LAG,world,
    real,sha,read,write,save,sample,coast,coast_source,base,vertical,held)
from s2r_impulse.echo_source import SCALE_SOURCE
from .brake_plant import simulate,at_joint,estimated,predicted
from .brake import budget,rates,before,require

HERE=s.HERE.parents[1]/'task_p30w_s2r_continuum/brake'
PIN='b35868cd1d48e4681804060beeefa7c1e82929c53074fd6b0b9a06f0c5781bdd'
GROUP='05a847f9e16df247ecfb985f0660ce84df1307945998e9caf885be3e4b311663'
SCALE='36f58168fd1ad60da2aa99af0b673a1f36318f12e1725720f0705c59977545d2'
ARMS=[('base',0,0)]+[(label+str(ms),ms,d) for ms in [0,40,80] for label,d in [('align',1),('reverse',-1)]]
rms=real.rms

def check():
    require(sha(s.HERE/'SHA256SUMS')==GROUP and sha(s.HERE.parent/'SHA256SUMS')==PIN and
            sha(SCALE_SOURCE)==SCALE,'history')
    for line in (s.HERE/'SHA256SUMS').read_text().splitlines():
        digest,file=line.split('  ',1)
        require(sha(real.ROOT/file)==digest,'source '+file)
    src=[HERE/'plan.md',*sorted(Path(__file__).parent.glob('brake*.py'))]
    plan={f.name:sha(f) for f in src if f.name!='brake_report.py'}
    require(plan==json.loads((HERE/'frozen.json').read_text()),'code changed')
    return dict(parent=PIN,slip=GROUP,scale=sha(SCALE_SOURCE),locked=plan,source=s.verify())


def effort_rows(w,key,mt,u,jt,j,grid,x,tau,hold,scale):
    t=jt[slice(*jt.searchsorted([hold-100*MS,hold+400*MS]))]
    z=sample(jt,j,t,0)
    floor=grid.searchsorted(t,'right')-1
    require(floor.min()>=0 and np.max(t-grid[floor])<STEP,'simulation bracket')
    def pd(lag):
        ix=mt.searchsorted(t-lag*MS,'right')-1
        require(ix.min()>=0 and np.max(t-lag*MS-mt[ix])<=4*MS,'stale PD reference')
        q,v,ff,kp,kd,limit=u[ix,:,:6].transpose(2,0,1)
        cap=np.minimum(limit,w.limit)
        expected=np.clip(ff+kp*(q-z[:,:,0])+kd*(v-z[:,:,1]),-cap,cap)
        return expected,ix
    a,ix=pd(0)
    b,ix5=pd(5)
    for axis,name in enumerate(AXES):
        raw=z[:,axis,2]
        normalized=raw/(scale if axis>=12 else 1.)
        cmd=u[ix,axis,:6]
        for lo,hi in [(-100,0),(0,20),(20,60),(60,100),(100,200),(200,400)]:
            mask=(t>=hold+lo*MS)&(t<hold+hi*MS)
            require(mask.sum()>=5,'short feedback')
            f=floor[mask]
            ref=z[mask,axis,:2]
            obs=x[f][:,[10+axis,26+axis]]
            e=raw[mask]
            en=normalized[mask]
            sim=tau[f,axis]
            p=a[mask,axis]
            p5=b[mask,axis]
            target=cmd[mask]
            yield dict(key=key,axis=name,lo_ms=lo,hi_ms=hi,n=len(f),first=t[mask][0],last=t[mask][-1],
                raw=real.fingerprint(t[mask],ref,e,mt[ix[mask]],target,mt[ix5[mask]],u[ix5[mask],axis,:6]),
                target_q=target[:,0].mean(),target_dq=target[:,1].mean(),ff=target[:,2].mean(),
                kp=target[:,3].mean(),kd=target[:,4].mean(),q=ref[:,0].mean(),dq=ref[:,1].mean(),
                predicted_q=obs[:,0].mean(),predicted_dq=obs[:,1].mean(),rmse_q=rms(obs[:,0]-ref[:,0]),
                rmse_dq=rms(obs[:,1]-ref[:,1]),effort=e.mean(),legacy=en.mean(),sim=sim.mean(),
                pd=p.mean(),pd5=p5.mean(),rms_pd=rms(p-e),rms_pd5=rms(p5-e),rms_pd_legacy=rms(p-en),
                rms_pd5_legacy=rms(p5-en),rms_sim=rms(sim-e),rms_sim_legacy=rms(sim-en),
                max_effort=max(abs(e)),max_ctrl=max(abs(sim)))


def budget_rows(w,key,t,z,truth,jt,j,ix,x,imp,hold,sign,baseline,out):
    sim=predicted(w,x[ix])
    series={}
    for how in ('last','interp','next'):
        q=at_joint(t,jt,j,how)
        mapped=estimated(w,z,q)
        series[how]=mapped
        b=budget(t,mapped,sim)
        require(abs(sign*b['total']-baseline)<1e-8,'historical closure')
        out['分解'].append(dict(key=key,method=how,sign=sign,
            **{n:v*sign for n,v in b.items()},initial_real=sign*mapped[0,1],initial_sim=sign*sim[0,1]))
    obs=series['last']
    real_rate=rates(obs)*sign
    sim_rate=rates(sim)*sign
    rdeg=np.degrees(np.cumsum(coast.steps(t,real_rate)))
    sdeg=np.degrees(np.cumsum(coast.steps(t,sim_rate)))
    require(np.max(abs(rdeg-truth))<1.e-8,'measured angles')
    impulse=(imp[ix]-imp[ix[0]])*sign
    observed=(obs[:,1]-obs[0,1])*sign
    predicted_change=(sim[:,1]-sim[0,1])*sign
    drift=predicted_change-impulse.sum(axis=1)
    require(np.max(np.abs(drift))<.03,'large discrete momentum residual')
    for n,ts in enumerate(t):
        out['逐帧'].append(dict(key=key,stamp=ts,ms=(ts-hold)/MS,idx=ix[n],real=rdeg[n],sim=sdeg[n],
           real_rate=real_rate[n],sim_rate=sim_rate[n],real_gyro=z[n,5]*sign,sim_gyro=x[ix[n],9]*sign,
           measured=sign*obs[n,1],mapped_linear=sign*series['interp'][n,1],mapped_next=sign*series['next'][n,1],
           predicted=sign*sim[n,1],measured_change=observed[n],sim_change=predicted_change[n],
           sum_external=impulse[n].sum(),residual=drift[n],**dict(zip(['FL','FR','RL','RR'],impulse[n])),
           I=obs[n,0],I_sim=sim[n,0],real_lean=obs[n,2]*sign,sim_lean=sim[n,2]*sign,
           real_leg=obs[n,3]*sign,sim_leg=sim[n,3]*sign,real_wheel=obs[n,4]*sign,sim_wheel=sim[n,4]*sign))
    # Contributions of all changes in H, split by observed interval ending times.
    dt=np.diff(t)*.5e-9
    reverse=np.cumsum(((np.r_[0.,dt]+np.r_[dt,0.])*.5*(1/obs[:,0]+1/sim[:,0]))[::-1])[::-1]
    weighted=np.degrees(np.diff(predicted_change-observed)*reverse[1:])
    require(abs(weighted.sum()-out['分解'][-3]['net'])<1.e-8,'weighted changes')
    elapsed=(t[1:]-hold)/MS
    for lo,hi in [(0,20),(20,60),(60,100),(100,200),(200,410)]:
        mask=(elapsed>=lo)&(elapsed<hi)
        require(mask.any(),'no IMU sample in bin')
        delta=np.diff(impulse,axis=0)[mask].sum(axis=0)
        out['冲量'].append(dict(key=key,lo=lo,hi=hi,start=t[:-1][mask][0],end=t[1:][mask][-1],
                 observed=np.diff(observed)[mask].sum(),predicted=np.diff(predicted_change)[mask].sum(),
                 weighted=weighted[mask].sum(),residual=np.diff(drift)[mask].sum(),
                 **dict(zip(['FL','FR','RL','RR'],delta))))


def trial(w,ids,row,locks,anchor,scale,out):
    key=row['key'];status=anchor['status']
    hold=int(row['hold']);sign=int(row['sign'])
    data,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    require(not any(x['unequal'] for x in mirror),'mismatched duplicate')
    jt,j,_=data['state'];it,imu,_=data['imu'];mt,u,_=data['target']
    perm=base.order(NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    ii,jj=s.locate(it,jt,hold,120*MS,10*MS,4*MS)
    at=it[ii]
    origin,_=s.initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1];z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    v=np.c_[j[st,:12,0],j[st,12:,1]]
    q=mt.searchsorted(hold)
    mask=(u[:,12:,1]==0)&(u[:,12:,3]==0)&(u[:,12:,4]==5)
    require(mt[q]==hold and not mask[q-1].all() and mask[q:].all() and not j[:,:,6].any()
            and not s.jumps(u[mt.searchsorted(at-10*MS):mt.searchsorted(t[-1])+1]),'hold')
    gaps={}
    for name,seq,limit in [('imu',it,10),('joint',jt,4),('mit',mt,4)]:
        lo,hi=seq.searchsorted([at-4*MS,t[-1]])
        require(0<lo<hi<len(seq),'clock boundary')
        dt=np.diff(seq[lo-1:hi+1])
        require(0<dt.min() and dt.max()<=limit*MS,'gap')
        gaps[name+'_max_ns']=dt.max()
    grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
    tape=held(mt,u[:,:,:6],grid,LAG)
    src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
    target=real.fingerprint(grid,tape)
    require(anchor['source']==src and anchor['target']==target and (key in ABORT)==(status=='aborted'),'historical source')
    ix=grid.searchsorted(t,'right')-1
    require(np.min(ix)>=0 and np.max(t-grid[ix])<STEP,'state index')
    for arm,lead,direction in ARMS:
        cut=hold-lead*MS
        n,a,b=before(grid,it,jt,cut)
        require(jt[b]<=it[a]<=grid[n]<cut<=hold,'future')
        goal=estimated(w,imu[a:a+1],j[b:b+1])[0,1]
        x,tau,imp,stats=simulate(w,ids,origin,tape,n,goal,direction)
        if direction==0:
            reference=x,tau,imp
        X,U,I=reference
        require(np.array_equal(x[:n],X[:n]) and np.array_equal(tau[:n],U[:n])
               and np.array_equal(imp[:n+1],I[:n+1]) and np.array_equal(x[n,:7],X[n,:7])
               and np.array_equal(x[n,10:],X[n,10:]),'altered history')
        view=x[ix]
        virtual=np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]]
        angles=coast.angles(t,virtual)
        tilt=np.degrees(np.arccos(np.clip((vertical(virtual[:,6:])*vertical(z[:,6:])).sum(axis=1),-1,1)))
        axes=sample(grid,x,times,STEP)
        err=np.c_[axes[:,10:22],axes[:,38:42]]-v
        sim=sign*angles[-1,0]
        common=dict(key=key,session=key[0],status=status,arm=arm)
        score=dict(**common,sign=sign,seed=at,hold=hold,t0=t[0],end=t[-1],fix=grid[n],
              source_imu=it[a],source_joint=jt[b],lag_imu_ms=(grid[n]-it[a])/MS,lag_joint_ms=(it[a]-jt[b])/MS,
              trace=real.fingerprint(x,tau),target=target,source=src,**stats,**gaps,measured=truth[-1],
              sim=sim,err=sim-truth[-1],abs_deg=abs(sim-truth[-1]),yaw_rms=rms(angles[:,0]*sign-truth),
              entry_deg_s=np.degrees(sign*coast.yaw_rate(z[:,6:],z[:,3:6])[0]),
              predicted_deg_s=np.degrees(sign*coast.yaw_rate(virtual[:,6:],virtual[:,3:6])[0]),
              tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
              gyro=rms(view[:,7:10]-z[:,3:6]))
        if direction==0:
            require(all(str(score[k])==anchor[k] for k in
                   ('trace','hold','seed','sim','measured','tilt','wheel','leg','gyro','abs_deg')),'historical trace '+key)
            budget_rows(w,key,t,z,truth,jt,j,ix,x,imp,hold,sign,score['err'],out)
            out['指令反馈'].extend(effort_rows(w,key,mt,u,jt,j,grid,x,tau,hold,scale))
        out['回放'].append(score)
        out['逐轴'].extend(dict(**common,axis=name,unit='rad' if index<12 else 'rad/s',
                    rmse=rms(err[:,index]),bias=err[:,index].mean(),peak=max(abs(err[:,index])))
                           for index,name in enumerate(AXES))
        out['分支'].extend(dict(**common,stamp=ts,angle=angles[k,0]*sign,gyro=view[k,9]*sign,
                               tilt=tilt[k],impulse=(imp[ix[k]]-imp[ix[0]]).sum()*sign)
                        for k,ts in enumerate(t))


def run(dest):
    dest.mkdir(parents=True,exist_ok=False)
    provenance=check()
    records={r['key']:r for r in read(COAST/'动作.csv') if r['grade']=='全段'}
    anchors={r['key']:r for r in read(s.HERE/'正式/回放.csv') if r['mode']=='zero'}
    require(len(records)==len(anchors)==13 and set(records)==set(anchors)==set(TRAIN+TEST),'roster')
    locks=json.loads((COAST/'补充来源.json').read_text())
    prior=locks.copy()
    scale=json.loads(SCALE_SOURCE.read_text())['scale']
    w,ids=world()
    out=defaultdict(list)
    for key in TRAIN+TEST:
        trial(w,ids,records[key],locks,anchors[key],scale,out)
        print(key,out['回放'][-7]['err'],out['回放'][-6]['err'],flush=True)
        if key==TRAIN[-1]:
            save(dest/'C组.csv',out['回放'])
            write(dest/'冻结.json',dict(groups=[TRAIN,TEST],branches=ARMS,first=sha(dest/'C组.csv'),
                          source=provenance,wheel_scale=scale))
    require(prior==locks and len(out['回放'])==91,'source change')
    for name,rows in out.items():save(dest/(name+'.csv'),rows)
    from .brake_report import report
    report(dest,out)

if __name__=='__main__':run(Path(sys.argv[1]))
