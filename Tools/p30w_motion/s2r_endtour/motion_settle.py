"""Use the past 20 ms to initialize the support gap. No post-start state in the predictor."""
from .motion_impulse import link,integral,support,replay
from .motion_run import *
from s2r_coast.load_contact import points

def select(f,b):
    check(f.shape==(16,) and np.isfinite(f).all() and f.min()>=-1.e-8 and np.isfinite(b),'pre-loads')
    return int(np.abs(f-b).argmin())

def settings(gap,vz,dynamic):
    check(np.isfinite([gap,vz,dynamic]).all(),'transfer')
    return dict(base=(0.,0.),carry=(gap,vz),gap=(gap,0.),speed=(0.,vz),coupled=(gap,dynamic),
                depth2=(-.002,0.),depth5=(-.005,0.))

BRANCHES=tuple(settings(0.,0.,0.))

def transfer(w,ids,it,imu,jt,j,mt,u,seed):
    m=w.model
    check(it[-1]==seed and jt[-1]<=seed and mt[-1]<=seed and len(it)>=9,'cut')
    start=it[-5]
    a=jt.searchsorted(start,'right')
    b=mt.searchsorted(start,'right')
    early,_,_,_=observe(w,ids,it[:-4],imu[:-4],jt[:a],j[:a],mt[:b],u[:b],start,LAG)
    late,_,_,_=observe(w,ids,it,imu,jt,j,mt,u,seed,LAG)
    d,_=dr.s.initialize(w,ids,imu[-5],j[a-1,:,0],j[a-1,:,1],0)
    z,_=dr.s.initialize(w,ids,imu[-1],j[-1,:,0],j[-1,:,1],0)
    seconds=(seed-start)*1.e-9
    target=support(m.body_subtreemass[1],seconds,integral(it[-5:],late['acceleration']),link(m,z)-link(m,d))
    grid=start+STEP*np.arange(40,dtype=np.int64)
    check(grid[-1]<seed and abs(seconds-.02)<.0005,'history')
    tape=held(mt,u[:,:,:6],grid,LAG)
    scores=[]
    for mm in range(16):
        trial=copy(d)
        trial.qpos[2]-=mm*.001
        trial.qvel[2]=early['vz']['dynamic']
        mj.mj_forward(m,trial)
        trial.qacc_warmstart[:]=0.
        obs=[]
        def monitor(i,state):
            obs.append(state.qfrc_constraint[2])
            if i==39:obs.append(copy(state))
        replay(w,trial,tape,monitor)
        end=obs.pop()
        mj.mj_forward(m,end)
        gap=points(m,end,ids)[1][:,2].min()
        scores.append(dict(mm=mm,start=start,earliest=it[-9],seconds=seconds,early_vz=trial.qvel[2],
                latest_imu=it[-1],latest_joint=jt[-1],latest_mit=mt[-1],latest_step=grid[-1],
                target=target,average=np.mean(obs),gap=gap,vz=end.qvel[2],past=real.fingerprint(grid,tape)))
    idx=select(np.array([k['average'] for k in scores]),target)
    for s in scores:s['chosen']=int(s['mm']==idx)
    best=scores[idx]
    return settings(best['gap'],best['vz'],late['vz']['dynamic']),scores,best

def profile(key,dest):
    w,ids=dr.world()
    m=w.model
    anchors={int(x['lead']):x for x in read(dest/'回放.csv') if x['key']==key and x['arm']=='base'}
    refs={int(x['lead']):x for x in read(dest/'垂直动量.csv') if x['key']==key and x['arm']=='base'}
    check(set(anchors)==set(refs)==set(LEADS),'M8 references')
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    raw=estimated(w,z,at_joint(t,jt,j,'last'))
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    expected=np.c_[j[st,:12,0],j[st,12:,1]]
    stop=int(np.abs(t-(hold+180*MS)).argmin())
    out=defaultdict(list)
    for lead in LEADS:
        ref=anchors[lead]
        impulse=refs[lead]
        ii,jj=dr.s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii]
        mid=mt.searchsorted(at,'right')
        arms,scan,best=transfer(w,ids,it[:ii+1],imu[:ii+1],jt[:jj+1],j[:jj+1],mt[:mid],u[:mid],at)
        check(abs(best['target']-float(impulse['before_prev']))<1.e-7,'independent load estimates')
        tag=dict(key=key,session=key[0],lead=lead,seed=at)
        out['前窗扫描'].extend({**tag,**r} for r in scan)
        origin,_=dr.s.initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        ix=grid.searchsorted(t,'right')-1
        check(ref['source']==src and ref['target']==target and int(ref['seed'])==at,'paired tape')
        for arm,(gap,velocity) in arms.items():
            d=copy(origin)
            d.qvel[2]=velocity
            d.qpos[2]+=gap
            mj.mj_forward(m,d)
            d.qacc_warmstart[:]=0.
            check(np.array_equal(d.qpos[3:],origin.qpos[3:]) and np.array_equal(d.qvel[3:],origin.qvel[3:])
                and not d.qvel[:2].any() and abs(points(m,d,ids)[1][:,2].min()-gap)<1.e-9,'transfer only')
            forces=[]
            def monitor(i,state):
                if i<40:forces.append(state.qfrc_constraint[2])
                if i==39:forces.append(state.qvel[2])
            x,tau=replay(w,d,tape,monitor)
            dv=forces.pop()-velocity
            force=np.mean(forces)
            trace=real.fingerprint(x,tau)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            common=dict(**tag,arm=arm,status=ref['status'])
            metric=dict(**common,history=ref['history'],vz=velocity,hold=hold,feedback=jt[jj],
                   history_start=best['earliest'],previous_mit=mt[mid-1],start_ns=t[0],end_ns=t[-1],
                   target=target,source=src,trace=trace,measured=truth[-1],sim=angles[-1],
                   err=angles[-1]-truth[-1],abs_deg=abs(angles[-1]-truth[-1]),
                   err180=angles[stop]-truth[stop],entry_h=(sim[0,1]-raw[0,1])*sign,
                   tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                   gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth),gap=gap,chosen=best['mm'],
                   sim_force=force,sim_dv=dv,force_err=force-float(impulse['after_force']),
                   last_err=force-float(impulse['after_prev']),dv_err=dv-float(impulse['after_dv']))
            if arm=='base':
                check(all(str(metric[k])==ref[k] for k in ('trace','target','source','seed','measured','sim',
                        'leg','wheel','gyro','entry_h','err','tilt','feedback','end_ns','start_ns'))
                        and abs(force-float(impulse['sim_force']))<1.e-7,'M8 anchor')
            out['沉降回放'].append(metric)
            out['沉降逐轴'].extend(dict(**common,axis=name,unit='rad' if a<12 else 'rad/s',
                 rmse=rms(err[:,a]),bias=err[:,a].mean(),peak=max(abs(err[:,a]))) for a,name in enumerate(AXES))
    return out

def settle(dest):
    verify()
    rows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            for key,tables in zip(keys,pool.map(profile,keys,[dest]*len(keys)),strict=True):
                for label,table in tables.items():rows[label].extend(table)
                print('M8',key,len(tables['沉降回放']),flush=True)
            if keys==TRAIN:
                save(dest/'沉降C组.csv',rows['沉降回放'])
                write(dest/'沉降冻结.json',dict(ancestor=sha(dest/'追加冻结.json'),sha=sha(dest/'沉降C组.csv'),
                    plan=sha(HERE/'沉降计划.md'),calc=sha(Path(__file__)),methods=BRANCHES,train=TRAIN,test=TEST))
    for name,size in [('前窗扫描',832),('沉降回放',364),('沉降逐轴',5824)]:
        check(len(rows[name])==size,name)
        save(dest/(name+'.csv'),rows[name])
    verify()

if __name__=='__main__':settle(Path(sys.argv[1]))
