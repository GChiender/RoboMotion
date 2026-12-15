"""Calibrate a single C prefix, then lock both coordinate changes during the simulation."""
from s2r_wheelphase.longer import (starts,cases,ref,MS,STEP,points,material,mj,np,arm_tape,replay,
    digest,ProcessPoolExecutor,multiprocessing,copy,patch)
from .source import HERE,OLD,PIN,require,sha,put,read,dump,Path
from .level import transform,restore,solve
import sys
ZERO=(np.zeros(2),np.zeros(4))
def fit(job):
    k,r,a,perm,rows,_=job
    _,state,_=ref.plant.predict(k,r,a,set())
    w=state['world']
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    on=int(rows[0][1]['start_ns'])
    it=r['raw_imu_send_ns']
    take=(it>=on-700*MS)&(it<on-100*MS)
    t=it[take];im=r['raw_imu'][take]
    jt=r['send_ns'];idx=jt.searchsorted(t,'right')-1
    require(len(t)>=110 and np.diff(t).max()<=10*MS and idx.min()>=0 and (t-jt[idx]).max()<=4*MS,'fit timing')
    v=r['q'][idx][:,perm]
    require(np.max(abs(v[:,:12]-v[:1,:12]))<.04 and np.max(abs(im[:,3:6]))<.1,'moving prefix')
    d=mj.MjData(w.model)
    def heights(a,z):
        h=[]
        for q,m in zip(v,transform(im,a),strict=True):
            d.qpos[3:7]=m[[9,6,7,8]]/np.linalg.norm(m[6:10])
            d.qpos[w.qi]=q
            d.qpos[w.qi[8:12]]+=z
            mj.mj_fwdPosition(w.model,d)
            h.append(points(w.model,d,ids)[1][:,2])
        return np.median(h,0)
    a,z=ZERO
    rot=solve(lambda b:heights(b,z),2)
    calf=solve(lambda b:heights(a,b),4)
    residual=solve(lambda b:heights(rot,b),4)
    params=dict(gap120=ZERO,att=(rot,z),calf=(a,calf),both=(rot,residual))
    records=[]
    for name,(x,y) in params.items():
        h=heights(x,y)
        records.append(dict(clip=k,arm=name,before_ns=on,start_ns=int(t[0]),end_ns=int(t[-1]),n=len(t),
            prefix=digest(t,im,jt[idx],v),roll=np.degrees(x[0]),pitch=np.degrees(x[1]),
            gap_mm=np.ptp(h)*1e3,**{'calf_'+side:y[i] for i,side in enumerate(ref.LEGS)},
            **{'height_'+side:(h[i]-min(h))*1e3 for i,side in enumerate(ref.LEGS)}))
    print(k,records,flush=True)
    return params,records
def run_case(job):
    k,r,a,perm,rows,_=job
    z,state,_=ref.plant.predict(k,r,a,set())
    require(digest(z['history'],z['mit'])==next(x['forecast'] for x in read(ref.OLD) if x['clip']==rows[0][0]),'baseline')
    w=state['world']
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt=r['send_ns'];j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    out=[];sums=[]
    for name,row in rows:
        on,off=map(int,[row['start_ns'],row['stop_ns']])
        for i in starts(it,on,off):
            b=int(it[i])
            for t,limit in ((jt,4),(tx,4),(it,10)):
                left,right=t.searchsorted([it[i-24]-8*MS,b+480*MS])
                require(0<left<right<len(t) and 0<np.diff(t[left-1:right+1]).min()<=np.diff(t[left-1:right+1]).max()<=limit*MS,'gap')
            grid=b+np.arange(960)*STEP
            raw=arm_tape('record',b,grid,tx,u,None,None)
            prior=base[name,b]
            require(prior['command']==digest(grid,raw),'tape')
            p=jt.searchsorted(b,'right')-1
            hist=slice(i-24,i+1)
            first=jt.searchsorted(it[i-24],'right')-1
            block=j[first:p+1];clock=jt[first:p+1]
            candidates={}
            for label,(ang,zero) in params.items():
                obs=transform(imu[hist],ang)
                poses=block.copy();poses[:,8:12,0]+=zero
                velocities,gaps,hash0=material(w,ids,it[hist],obs,clock,poses)
                d,_=ref.dr.s.initialize(w,ids,obs[-1],*poses[-1].T,1)
                candidates[label]=(velocities['gap120'],d,gaps,hash0)
            require(candidates['gap120'][3]==prior['history'],'original sample')
            for label in params:
                for part in (['full'] if label=='gap120' else ['full','pose','velocity']):
                    shape='gap120' if part=='velocity' else label
                    speed='gap120' if part=='pose' else label
                    arm=label if part=='full' else label+'_'+part
                    _,d,gaps,h=candidates[shape]
                    x0=copy.copy(d)
                    x0.qvel[:3]=candidates[speed][0]
                    mj.mj_forward(w.model,x0);x0.qacc_warmstart[:]=0.
                    ang,zero=params[shape]
                    tape=raw.copy();tape[:,8:12,0]+=zero
                    x,tau=replay(w,x0,tape)
                    trace=digest(x,tau)
                    if label=='gap120':require(trace==prior['trace'],'baseline mismatch')
                    x=restore(x,ang,zero)
                    np.testing.assert_allclose(x[0,10:26],j[p,:,0],rtol=0,atol=1e-12)
                    key=dict(session='D' if k=='D1' else 'C',clip=name,ms0=(b-on)/MS,seed_ns=b,arm=arm)
                    sums.append(dict(**key,shape=shape,speed=speed,history=h,velocity_history=candidates[speed][3],
                        command=prior['command'],tape=digest(grid,tape),trace=trace,observed=digest(x),
                        gap_mm=1e3*np.ptp(gaps),vx=x0.qvel[0],vy=x0.qvel[1],vz=x0.qvel[2]))
                    with patch.object(ref,'PERIODS',(40,120,240,480)):
                        out.extend(ref.compare(dict(**key,b_ns=b,skip=0),jt,j,it,imu,grid,x))
    print(k,len(out),flush=True)
    return out,sums
def run(dest,n):
    global params,base
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    items=list(cases())
    params,records=fit(min([i for i in items if i[0]!='D1'],key=lambda i:int(i[4][0][1]['start_ns'])))
    base={(r['clip'],int(r['seed_ns'])):r for r in read(OLD/'延伸/摘要.csv') if r['arm']=='gap120'}
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:res=list(pool.map(run_case,items))
    dest.mkdir()
    dump(dest/'前缀.csv',records)
    for k,name in enumerate(('逐窗','摘要')):
        rows=[r for part in res for r in part[k]]
        require(len(rows)==1140*(4 if k==0 else 1),'window count')
        dump(dest/(name+'.csv'),rows)
    require([r for r in read(dest/'逐窗.csv') if r['arm']=='gap120']==[r for r in read(OLD/'延伸/长窗.csv') if r['arm']=='gap120' and r['skip']=='0'],'score')
    put(dest/'方案.json',dict(parent=PIN,inputs=[i[-1] for i in items],mujoco=mj.__version__,
        code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('level.py'),HERE/'plan.md']}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
