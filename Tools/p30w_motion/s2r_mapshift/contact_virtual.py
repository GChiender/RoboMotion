"""Ideal, synchronised synthetic IMU and joints. Truth is only used in this audit."""
from .contact_run import (check,HERE,Path,sha,read,save,write,json,np,mj,sys,TRAIN,TEST,
       LEADS,STEP,dr,COAST,coast_source,AXES,held,LAG,real,replay,verify,ProcessPoolExecutor)
from .contact_solver import placement,estimate,grid
from .contact import fit
from statistics import mean

def observe(t,a):
    check(t.shape==(9,42) and a.shape==(9,3) and np.isfinite(a).all() and np.isfinite(t).all()
          and max(abs(np.linalg.norm(t[:,3:7],axis=1)-1))<1.e-8,'synthetic input')
    z=np.c_[np.zeros((9,3)),t[:,7:10],t[:,[4,5,6,3]]]
    for i,s in enumerate(t):
        m=np.empty(9)
        mj.mju_quat2Mat(m,s[3:7])
        z[i,:3]=m.reshape(3,3).T@(a[i]+[0.,0.,9.81])
    return z

def nearest(c):
    check(c.shape==(2,) and np.isfinite(c).all(),'compression')
    return int(np.argmin(np.sum((grid()-c)**2,axis=1))),bool(min(c)>=0 and max(c)<=.015)

def pins():
    return {p.name:sha(p) for p in (HERE/'闭环自检.md',HERE/'frozen.json',Path(__file__))}

def trial(job):
    key,dest=job
    w,ids=dr.world()
    anchors={int(r['lead']):r for r in read(dest/'回放.csv') if r['key']==key and r['arm']=='base'}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'mirror')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    out=[]
    for lead in LEADS:
        ref=anchors[lead];seed=int(ref['seed'])
        ii=it.searchsorted(seed);jj=jt.searchsorted(seed,'right')-1
        ini=placement(w,ids,imu[ii],j[jj,perm])
        check(w.model.opt.gravity[2]==-9.81 and it[ii]==seed and jt[jj]==int(ref['feedback']),'alignment')
        stamps=seed+np.arange(161,dtype=np.int64)*STEP
        tape=held(mt,u[:,perm,:6],stamps,LAG)
        log=[];speed=[ini.qvel[2]]
        def monitor(i,d):
            log.append([*d.qacc[:3],d.qfrc_constraint[2]])
            speed.append(d.qvel[2])
        x,tau=replay(w,ini,tape,monitor)
        sensor=np.asarray(log)
        select=np.arange(80,161,10)
        z=observe(x[select],sensor[select,:3])
        obs=np.stack([x[select,10:26],x[select,26:42]],axis=2)
        ts=stamps[select]
        tag=dict(key=key,session=key[0],lead=lead,seed=seed,end=ts[-1],trace=real.fingerprint(x,tau,sensor))
        result,frames,cells=estimate(tag,w,ids,ts,z,obs,tape[select],'ideal')
        # Truth below does not enter the estimator.
        rigid=np.array([r['origin'] for r in frames])
        acc=np.array([r['accel_z'] for r in frames])
        actual=x[select,2]
        velocities=np.array(speed)[select]
        c=(rigid-actual)[[0,-1]]
        oracle,in_grid=nearest(c)
        gridrow=cells[oracle]
        force=sensor[:,3]
        true=np.array([force[80:120].mean(),force[120:160].mean()])*.020
        sparse=np.array([result['early_target'],result['late_target']])
        check(np.allclose(acc,sensor[select,2],atol=1e-8,rtol=0),'orientation')
        # Constant acceleration between sampled times is *not* assumed.
        # Signed out-of-grid displacements are permitted only in this truth check.
        zx,vx=fit(ts,acc,actual,np.zeros((1,2)))
        report=dict(**tag,early_mm=c[0]*1000,late_mm=c[1]*1000,eligible=int(in_grid),
             winner=result['best'],nearest=oracle,delta_ns=ts[-1]-ts[0],
             first_impulse_error=sparse[0]-true[0],second_impulse_error=sparse[1]-true[1],
             actual_vz=velocities[-1],actual_z=actual[-1],ideal_velocity_error=vx[0,-1]-velocities[-1],
             ideal_path_error_mm=1000*np.max(abs(zx[0]-actual)))
        for arm,h,v in [('base',rigid[-1],0.),('rolling40',rigid[-1],result['rolling40']),
               ('solved',result['z'],result['vz']),('nearest',gridrow['final_z'],gridrow['final_vz']),
               ('endpoint_oracle',actual[-1],vx[0,-1])]:
            out.append(dict(**report,arm=arm,pred_height=h,pred_speed=v,
                            height_error_mm=1000*(h-actual[-1]),speed_error=v-velocities[-1]))
    return out

def freeze(dest):
    return dict(code=pins(),primary=sha(dest/'冻结.json'),runs=sha(dest/'自检C组.csv'),
                train=list(TRAIN),development=list(TEST))

def report(dest,create=False):
    verify()
    check(json.loads((dest/'自检冻结.json').read_text())==freeze(dest),'virtual lock')
    rows=read(dest/'自检.csv')
    check([r for r in rows if r['key'] in TRAIN]==read(dest/'自检C组.csv'),'C rows')
    summary=[]
    for s in ('C','D','all'):
        for arm in ('base','rolling40','solved','nearest','endpoint_oracle'):
            samples=[r for r in rows if r['arm']==arm and s in ('all',r['session'])]
            check(len(samples)=={'C':36,'D':16,'all':52}[s] and
                  len({(x['key'],x['lead']) for x in samples})==len(samples),'sample size')
            check(all(abs(float(x['speed_error'])-float(x['pred_speed'])+float(x['actual_vz']))<1.e-10 and
                abs(float(x['height_error_mm'])*.001-float(x['pred_height'])+float(x['actual_z']))<1.e-10
                and int(x['end'])-int(x['seed'])==80000000 for x in samples),'errors')
            mae=lambda k:mean(abs(float(x[k])) for x in samples)
            summary.append(dict(session=s,arm=arm,n=len(samples),in_grid=sum(int(x['eligible']) for x in samples),
                velocity_mae=mae('speed_error'),height_mae_mm=mae('height_error_mm'),
                first_impulse_mae=mae('first_impulse_error'),second_impulse_mae=mae('second_impulse_error'),
                path_mae_mm=mae('ideal_path_error_mm')))
    if create:save(dest/'自检汇总.csv',summary)
    check(read(dest/'自检汇总.csv')==[{k:str(v) for k,v in r.items()} for r in summary],'summary')
    print('synthetic',len(rows),'rows',flush=True)

def run(dest):
    verify()
    check(json.loads((HERE/'virtual.json').read_text())==pins(),'virtual design')
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:check(json.loads((dest/'自检冻结.json').read_text())==freeze(dest),'pre D')
            for k,v in zip(keys,pool.map(trial,[(k,dest) for k in keys]),strict=True):
                rows.extend(v);print(k,len(v),flush=True)
            if keys==TRAIN:
                save(dest/'自检C组.csv',rows)
                write(dest/'自检冻结.json',freeze(dest))
                print('frozen',sha(dest/'自检冻结.json'),flush=True)
    save(dest/'自检.csv',rows)
    report(dest,True)
if __name__=='__main__':
    (report if sys.argv[2:]==['--check'] else run)(Path(sys.argv[1]))
