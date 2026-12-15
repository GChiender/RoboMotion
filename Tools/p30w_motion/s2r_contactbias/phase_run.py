"""Isolated rollouts, raw MIT only. Pre-cut labels and post-cut scores have separate inputs."""
from pathlib import Path
import sys,copy,numpy as np
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from s2r_wheelphase.longer import cases,starts
from s2r_wheelphase.roll import (ref,read,put,require,dump,sha,MS,STEP,mj,points,normals,
                              digest,replay,arm_tape,material,HERE as OLD)
from .phase_math import held,phenotype,segment,energy,rms,offsets
PIN='ab0537fd0382bf5021ae31139c3322fef20c1bce0e0abee35194aabe7baacc88'
HERE=OLD.parents[1]/'task_p30w_s2r_contactbias/phase'
BINS=[(i,i+40) for i in range(0,480,40)]+[(0,120),(0,240),(0,480),(120,240),(240,480)]
ARMS=('four','gap120')
def key(r):return r['clip'],int(r['seed_ns']),r['arm']

def label(w,ids,ti,im0,j0,m0):
    d=mj.MjData(w.model)
    z=[]
    for im,y in zip(im0,j0,strict=True):
        d.qpos[3:7]=im[[9,6,7,8]]/np.linalg.norm(im[6:10])
        d.qpos[w.qi]=y[:,0]
        mj.mj_fwdPosition(w.model,d)
        z.append(points(w.model,d,ids)[1][:,2]*1000.)
    z=np.array(z)
    return dict(**phenotype(z,m0),thin=phenotype(z,m0,2.5)['group'],
                thick=phenotype(z,m0,10.)['group'],prefix_ms=(ti[-1]-ti[0])/MS,
                prefix_digest=digest(ti,im0,j0,m0,z))

def scores(k,jt,j,it,imu,grid,x,loads):
    b=k['seed_ns']
    ji=segment(jt,b,0,480)
    ii=segment(it,b,0,480)
    jx=held(grid,x,jt[ji],STEP)
    ix=held(grid,x,it[ii],STEP)
    q=jx[:,10:22]-j[ji,:12,0]
    wheel=jx[:,38:]-j[ji,12:,1]
    gyro=ix[:,7:10]-imu[ii,3:6]
    tilt=np.degrees(np.arccos(np.clip(np.sum(ref.vertical(ix[:,[4,5,6,3]])*
                                      ref.vertical(imu[ii,6:10]),1),-1,1)))
    for lo,hi in BINS:
        a,m=[slice(*t.searchsorted([b+lo*MS,b+hi*MS])) for t in (jt[ji],it[ii])]
        hips=q[a,:4]
        f=loads[lo//5:hi//5]
        out=dict(**k,lo=lo,hi=hi,j_n=len(hips),i_n=len(tilt[m]),**energy(hips),
             leg8=rms(q[a,4:]),wheel=rms(wheel[a]),gyro=rms(gyro[m]),tilt=rms(tilt[m]),
             worst=max(map(rms,hips.T)),sim_diag_N=-np.mean(f@np.array([-1,1,1,-1.])))
        for side,h,n in zip(ref.LEGS,hips.T,f.T,strict=True):
            out['hip_'+side]=rms(h)
            out['bias_'+side]=float(h.mean())
            out['sim_N_'+side]=float(n.mean())
        yield out

def run_case(case):
    k,r,a,perm,rows,_=case
    z,state,_=ref.plant.predict(k,r,a,set())
    require(digest(z['history'],z['mit'])==next(x['forecast'] for x in read(ref.OLD) if x['clip']==rows[0][0]),'baseline')
    w=state['world']
    ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    mapping={int(g):i for i,g in enumerate(ids)}
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt=r['send_ns']
    j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    seeds=[];traces=[];out=[]
    loads=np.empty((96,4))
    def monitor(i,d):
        if i%10:return
        loads[i//10]=normals(w.model,d,mapping)
        require(abs(loads[i//10].sum()-d.qfrc_constraint[2])<1e-5,'load')
    for name,row in rows:
        on,off=map(int,[row['start_ns'],row['stop_ns']])
        for shift in (0,150,300,450):
            indexes=offsets(it,on,off,shift)
            if shift==0:require(indexes==starts(it,on,off),'original')
            for i in indexes:
                b=int(it[i])
                ti=it[i-24:i+1]
                im0=imu[i-24:i+1]
                for t,limit in ((jt,4),(tx,4),(it,10)):
                    left,right=t.searchsorted([ti[0]-8*MS,b+480*MS])
                    require(0<left<right<len(t) and np.diff(t[left-1:right+1]).max()<=limit*MS,'gap')
                kind='turn' if k=='D1' else 'pure' if name in ref.PURE else 'other'
                item=dict(cohort=kind,clip=name,shift=shift,seed_ns=b,ms0=(b-on)/MS)
                j0=held(jt,j,ti,4*MS)
                seeds.append(dict(**item,**label(w,ids,ti,im0,j0,held(tx,u,ti,4*MS))))
                grid=b+np.arange(960)*STEP
                v,h,sig=material(w,ids,ti,im0,jt,j)
                d,_=ref.dr.s.initialize(w,ids,imu[i],*j0[-1].T,1)
                require(np.allclose(v['four'],d.qvel[:3],atol=1e-10,rtol=0),'init')
                raw=arm_tape('record',b,grid,tx,u,None,None)
                for arm in ARMS:
                    x0=copy.copy(d)
                    if arm!='four':
                        x0.qvel[:3]=v[arm]
                        mj.mj_forward(w.model,x0)
                        x0.qacc_warmstart[:]=0.
                    x,tau=replay(w,x0,raw,monitor)
                    group=dict(**item,arm=arm)
                    traces.append(dict(**group,history=sig,command=digest(grid,raw),trace=digest(x,tau),
                        vx=x0.qvel[0],vy=x0.qvel[1],vz=x0.qvel[2],load_hash=digest(loads)))
                    out.extend(scores(group,jt,j,it,imu,grid,x,loads))
        print(name,len(seeds),flush=True)
    return seeds,traces,out

def check(traces,out):
    known={key(r):r for r in read(OLD/'延伸/摘要.csv') if r['arm'] in ARMS}
    require(len(known)==228,'n')
    for r in traces:
        if r['shift']:continue
        prior=known.pop(key(r))
        require(all(str(r[f])==prior[f] for f in ('history','command','trace','vx','vy','vz')),'trace')
    require(not known,'coverage')
    recorded={(key(r),int(r['ms'])):r for r in read(OLD/'延伸/长窗.csv') if r['arm'] in ARMS and r['skip']=='0'}
    for r in out:
        if r['shift'] or r['lo']:continue
        prior=recorded.pop((key(r),r['hi']))
        for f in ('j_n','i_n','hip','leg8','wheel','gyro','tilt','worst'):
            require(abs(float(prior[f])-r[f])<=1e-12,'replay '+f)
    require(not recorded,'scores')

def evaluate(dest,n):
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'prior seal')
    items=list(cases())
    with ProcessPoolExecutor(n,mp_context=get_context('fork')) as pool:res=list(pool.map(run_case,items))
    data=[[r for part in res for r in part[i]] for i in range(3)]
    check(*data[1:])
    dest.mkdir()
    for rows,file in zip(data,('切点','轨迹','分段'),strict=True):dump(dest/(file+'.csv'),rows)
    put(dest/'来源.json',dict(parent=PIN,hashes={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('phase_math.py'),HERE/'plan.md')},
        cases={k:files for k,_,_,_,_,files in items}))
if __name__=='__main__':evaluate(Path(sys.argv[1]),int(sys.argv[2]))
