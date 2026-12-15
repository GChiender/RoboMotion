"""Reobserve 25 ms of pre-registered SR9 motion using the actual IMU board clocks."""
from statistics import mean
from .contact_run import (check,HERE,Path,sha,read,save,write,json,np,mj,sys,TRAIN,TEST,
       LEADS,STEP,dr,COAST,coast_source,AXES,held,LAG,real,replay,verify,ProcessPoolExecutor)
from .contact_solver import placement
from s2r_endtour.motion_impulse import link,support,integral,measured

ARMS=('base','gap','depth','solved')
def proxy(t,a,v,f,m):
    grid=STEP*np.arange(50,dtype=np.int64)
    check(t.shape==(5,) and t[0]>=0 and t[-1]<=grid[-1] and a.shape==v.shape==f.shape==(50,)
          and np.isfinite([a,v,f]).all(),'output clocks')
    span=t[-1]-t[0]
    wt=np.maximum(0,np.minimum(grid+STEP,t[-1])-np.maximum(grid,t[0]))
    check(wt.sum()==span and span>0,'overlap')
    dv=integral(t,np.interp(t,grid,a))
    r=np.interp(t[[0,-1]],grid,v)
    return float(f@wt/span),support(m,span*1.e-9,dv,r[1]-r[0])

def pins():
    return {p.name:sha(p) for p in (HERE/'采样偏差.md',HERE/'frozen.json',Path(__file__))}

def trial(job):
    key,dest=job
    w,ids=dr.world()
    m=w.model
    refs={(int(r['lead']),r['arm']):r for r in read(dest/'回放.csv') if r['key']==key and r['arm'] in ARMS}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'mirror')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    out=[];shifts=[]
    for lead in LEADS:
        seed=int(refs[lead,'base']['seed'])
        ii=it.searchsorted(seed);jj=jt.searchsorted(seed,'right')-1
        t=it[ii:ii+5]
        actual=measured(w,ids,imu[ii:ii+5],t,jt,j)
        stamps=seed+np.arange(50,dtype=np.int64)*STEP
        tape=held(mt,u[:,:,:6],stamps,LAG)
        for arm in ARMS:
            r=refs[lead,arm]
            d=placement(w,ids,imu[ii],j[jj])
            d.qpos[2]=float(r['height']);d.qvel[2]=float(r['vz'])
            mj.mj_forward(m,d);d.qacc_warmstart[:]=0.
            log=[]
            def monitor(i,state):
                log.append((float(state.qfrc_constraint[2]),float(state.qacc[2])))
            x,tau=replay(w,d,tape,monitor)
            force,acc=np.array(log).T
            rel=[]
            for y in x:
                v=mj.MjData(m)
                v.qpos[:7]=y[:7];v.qpos[w.qi]=y[10:26]
                v.qvel[3:6]=y[7:10];v.qvel[w.vi]=y[26:42]
                rel.append(link(m,v))
            rel=np.array(rel)
            mass=m.body_subtreemass[1]
            tag=dict(key=key,session=key[0],lead=lead,seed=seed,arm=arm)
            a=force[:40].mean()
            b,c=proxy(t-seed,acc,rel,force,mass)
            f=actual['force']
            check(a==float(r['sim_force']) and f==float(r['real_force']),'paired support')
            out.append(dict(**tag,duration_ns=t[-1]-t[0],native=a,same_span=b,sampled=c,observed=f,
                  observed_last=actual['prev'],duration_err=b-a,alias_err=c-b,original=a-f,
                  matched=c-f,matched_last=c-actual['prev'],trace=real.fingerprint(x,tau,force,acc,rel)))
            for offset in range(10):
                tt=STEP*(offset+np.arange(5,dtype=np.int64)*10)
                u0,u1=proxy(tt,acc,rel,force,mass)
                shifts.append(dict(**tag,phase_us=offset*500,native=u0,sampled=u1,alias_err=u1-u0))
    return out,shifts

def freeze(dest):
    return dict(code=pins(),primary=sha(dest/'冻结.json'),runs=sha(dest/'同窗C组.csv'),
                phasing=sha(dest/'相位C组.csv'),train=list(TRAIN),development=list(TEST))

def report(dest,create=False):
    verify()
    check(json.loads((dest/'同窗冻结.json').read_text())==freeze(dest),'clock lock')
    rows=read(dest/'同窗.csv');shifts=read(dest/'相位.csv')
    for x,k in ((rows,'同窗'),(shifts,'相位')):
        check([r for r in x if r['key'] in TRAIN]==read(dest/(k+'C组.csv')),'C rows')
    check(len(shifts)==len(rows)*10 and len(rows)==208,'counts')
    lookup={(r['key'],r['lead'],r['arm'],int(r['phase_us'])):r for r in shifts}
    for r in rows:
        a,b,c,d=[float(r[k]) for k in ('native','same_span','sampled','observed')]
        check(all(abs(x-float(r[k]))<1.e-7 for k,x in (('duration_err',b-a),('alias_err',c-b),
                   ('original',a-d),('matched',c-d))),'differences')
        for p in range(10):
            u=lookup[r['key'],r['lead'],r['arm'],500*p]
            check(abs(float(u['sampled'])-float(u['native'])-float(u['alias_err']))<1e-8 and
                  (p!=0 or abs(float(u['native'])-a)<1e-8),'phase consistency')
    summary=[]
    for s in ('C','D','all'):
        for arm in ARMS:
            choose=lambda seq:[r for r in seq if r['arm']==arm and s in ('all',r['session'])]
            data=choose(rows)
            mae=lambda k:mean(abs(float(x[k])) for x in data)
            summary.append(dict(session=s,arm=arm,n=len(data),duration=mae('duration_err'),alias=mae('alias_err'),
                   initial=mae('original'),matched=mae('matched'),matched_last=mae('matched_last'),
                   alias_max=max(abs(float(x['alias_err'])) for x in data),
                   phase_mae=mean(abs(float(x['alias_err'])) for x in choose(shifts))))
    if create:save(dest/'同窗汇总.csv',summary)
    check(read(dest/'同窗汇总.csv')==[{k:str(v) for k,v in r.items()} for r in summary],'summary')
    print('time-aligned',len(rows),'rows',flush=True)

def run(dest):
    verify()
    check(json.loads((HERE/'impulse.json').read_text())==pins(),'sample design')
    rows=[];shifts=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:check(json.loads((dest/'同窗冻结.json').read_text())==freeze(dest),'pre D')
            for k,(r,v) in zip(keys,pool.map(trial,[(k,dest) for k in keys]),strict=True):
                rows.extend(r);shifts.extend(v);print(k,len(r),len(v),flush=True)
            if keys==TRAIN:
                save(dest/'同窗C组.csv',rows);save(dest/'相位C组.csv',shifts)
                write(dest/'同窗冻结.json',freeze(dest))
                print('frozen',sha(dest/'同窗冻结.json'),flush=True)
    save(dest/'同窗.csv',rows);save(dest/'相位.csv',shifts)
    report(dest,True)
if __name__=='__main__':
    (report if sys.argv[2:]==['--check'] else run)(Path(sys.argv[1]))
