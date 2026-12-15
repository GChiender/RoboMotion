"""Offline URDF-derived SR9. Experimental geometry is isolated within each trajectory."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys,json
import numpy as np
from s2r_continuum import brake_run as b
from s2r_continuum.brake import budget,require,rates
from s2r_continuum.brake_plant import predicted,estimated,at_joint
from s2r_continuum.brake_run import (s,TRAIN,TEST,ABORT,MS,STEP,LAG,AXES,COAST,real,
          coast,coast_source,read,save,sha,write,rms,held,sample,vertical)
from .dynamics_contact import ARMS,simulate
HERE=b.HERE.parents[1]/'task_p30w_s2r_sameworld/dynamics'
PIN='bf766c289743d2a8bea48d62dfde3c7e1a4ddb6c97b6963939eea788e8496c27'
GROUP='7906aad64e94abdc4db13203c46c96ad400cb7f5792fccaf94d8929283a61539'
LEADS=(120,80,160,240)
LEGS=('FL','FR','RL','RR')

def verify():
    require(sha(b.HERE.parent/'SHA256SUMS')==PIN and sha(b.HERE/'SHA256SUMS')==GROUP,'brake')
    for row in (b.HERE/'SHA256SUMS').read_text().splitlines():
        digest,path=row.split('  ',1)
        require(sha(real.ROOT/path)==digest,'brake files')
    stamps={x.name:sha(x) for x in [HERE/'plan.md',*(Path(__file__).with_name(n+'.py') for n in
               ('dynamics','dynamics_contact','dynamics_run'))]}
    require(stamps==json.loads((HERE/'frozen.json').read_text()),'prior registration')
    return dict(parent=PIN,baseline=GROUP,contract=stamps,source=b.check(),sr9=s.old.verify())

@lru_cache(None)
def world():
    return b.world()

def measure(key):
    w,ids=world()
    ref={int(p['lead']):p for p in read(s.old.HERE/'正式/回放.csv') if p['key']==key}
    prior,=[x for x in read(b.HERE/'正式/回放.csv') if x['key']==key and x['arm']=='base']
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    status=prior['status']
    hold=int(row['hold'])
    sign=int(row['sign'])
    data,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    require(not any(x['unequal'] for x in mirror) and (status=='aborted')==(key in ABORT),'source')
    jt,j,_=data['state'];it,imu,_=data['imu'];mt,u,_=data['target']
    perm=b.base.order(b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    require(not j[:,:,6].any() and not s.jumps(u[mt.searchsorted(hold-260*MS):mt.searchsorted(hold+410*MS)]),'MIT/axis')
    q=mt.searchsorted(hold)
    steady=(u[:,12:,1]==0)&(u[:,12:,3]==0)&(u[:,12:,4]==5)
    require(mt[q]==hold and not steady[q-1].all() and steady[q:].all(),'hold')
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    raw=estimated(w,z,at_joint(t,jt,j,'last'))
    require(abs(truth[-1]-float(row['mit_400']))<1e-6 and
            abs(np.degrees(np.cumsum(coast.steps(t,rates(raw)*sign)))-truth).max()<1e-7,'real yaw')
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    expected=np.c_[j[st,:12,0],j[st,12:,1]]
    points=[0,*[int(np.abs(t-(hold+a*MS)).argmin()) for a in (20,60,100,180)],len(t)-1]
    out=defaultdict(list)
    for lead in LEADS:
        ii,jj=s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii]
        origin,_=s.initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
        gaps={}
        for name,seq,limit in [('imu',it,10),('joint',jt,4),('mit',mt,4)]:
            lo,hi=seq.searchsorted([at-4*MS,t[-1]])
            require(0<lo<hi<len(seq),'clock bounds')
            dt=np.diff(seq[lo-1:hi+1])
            require(0<dt.min() and dt.max()<=limit*MS,'gap')
            gaps[name+'_max_ns']=dt.max()
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        require(ref[lead]['source']==src and ref[lead]['target']==target and ref[lead]['status']==status,'control')
        ix=grid.searchsorted(t,'right')-1
        require(ix.min()>=0 and max(t-grid[ix])<STEP,'grid')
        for arm in ARMS:
            tag=dict(key=key,session=key[0],status=status,lead=lead,arm=arm)
            x,tau,loads,pairs,imp,info=simulate(w,ids,origin,tape,arm)
            trace=real.fingerprint(x,tau)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            net=sign*(imp[ix]-imp[ix[0]])
            residual=sign*(sim[:,1]-sim[0,1])-net.sum(axis=1)
            require(abs(residual).max()<.03,'contact closure')
            j180=points[4]
            metric=dict(**tag,sign=sign,hold=hold,seed=at,feedback=jt[jj],start_ns=t[0],end_ns=t[-1],
                    target=target,source=src,trace=trace,steps=len(tape),**gaps,**info,
                    measured=truth[-1],sim=angles[-1],err=angles[-1]-truth[-1],abs_deg=abs(angles[-1]-truth[-1]),
                    err180=angles[j180]-truth[j180],entry_h=(sim[0,1]-raw[0,1])*sign,
                    yaw_rate=(rates(sim)[0]-rates(raw)[0])*sign,closure=abs(residual).max(),
                    tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                    gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth))
            if arm=='base':
                anchor=ref[lead]
                require(all(str(metric[k])==anchor[k] for k in
                    ('trace','target','source','seed','feedback','start_ns','end_ns','sim','measured','leg','wheel','gyro')),
                    'settle anchor '+key)
                if lead==120:require(all(str(metric[k])==prior[k] for k in ('trace','target','err','sim')),'brake anchor')
            out['回放'].append(metric)
            out['逐轴'].extend(dict(**tag,axis=name,unit='rad' if j<12 else 'rad/s',
                    rmse=rms(err[:,j]),bias=err[:,j].mean(),peak=max(abs(err[:,j]))) for j,name in enumerate(AXES))
            for jx,end in ((j180,180),(len(t)-1,400)):
                terms=budget(t[:jx+1],raw[:jx+1],sim[:jx+1])
                require(abs(terms['total']*sign-angles[jx]+truth[jx])<1.e-8,'closure')
                out['分解'].append(dict(**tag,window=end,span=(t[jx]-t[0])/MS,
                            **{n:v*sign for n,v in terms.items()}))
            for n,(idx,nominal) in enumerate(zip(points,(0,20,60,100,180,400),strict=True)):
                start=ix[points[n-1]] if n else 0
                stop=ix[idx]
                normal=loads[start:stop]
                impulses=(imp[stop]-imp[start])*sign
                delta=(sim[idx,1]-sim[points[n-1],1])*sign if n else None
                real_delta=(raw[idx,1]-raw[points[n-1],1])*sign if n else None
                out['窗口'].append(dict(**tag,window=nominal,stamp=t[idx],elapsed=(t[idx]-hold)/MS,
                    measured=truth[idx],sim=angles[idx],err=angles[idx]-truth[idx],
                    real_h=raw[idx,1]*sign,sim_h=sim[idx,1]*sign,delta=delta,expected_delta=real_delta,
                    residual=residual[idx],start_grid=grid[start],end_grid=grid[stop],
                    multi=int((pairs[start:stop]>1).sum()),duration_ms=(stop-start)*STEP/MS,
                    **dict(zip(LEGS,impulses)),**dict(zip(['force_'+k for k in LEGS],normal.mean(axis=0))),
                    **dict(zip(['loaded_'+k for k in LEGS],(normal>10).sum(axis=0)*STEP/MS))))
    require(locks==json.loads((COAST/'补充来源.json').read_text()),'new sources')
    return out

def run(dest):
    check=verify()
    dest.mkdir()
    allrows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            for key,g in zip(keys,pool.map(measure,keys),strict=True):
                for label,table in g.items():allrows[label].extend(table)
                print('replayed',key,len(g['回放']),flush=True)
            if keys==TRAIN:
                save(dest/'C组.csv',allrows['回放'])
                write(dest/'冻结.json',dict(source=check,session=TRAIN,review=TEST,
                   arms=ARMS,leads=LEADS,sha=sha(dest/'C组.csv'),primary='round50'))
    n=len(TRAIN+TEST)*len(ARMS)*len(LEADS)
    for label,count in [('回放',n),('逐轴',n*16),('分解',n*2),('窗口',n*6)]:
        require(len(allrows[label])==count,label)
        save(dest/(label+'.csv'),allrows[label])
    print('complete',n,len(allrows['逐轴']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
