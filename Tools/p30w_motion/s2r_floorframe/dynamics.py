"""Use the same recorded commands on the original 440 cuts. Each run starts cold."""
from s2r_contactbias.experiment import (fit,cases,ref,MS,STEP,mj,np,arm_tape,replay,material,digest,
    ProcessPoolExecutor,multiprocessing,copy,patch)
from s2r_contactbias.phase_math import offsets,energy
from s2r_hipphase.plant_math import sample
from s2r_wheelphase import fusion
from .frame import Frame,G
from .source import *
import sys
CLOCK=OLD/'缩放/摘要.csv'
GEOM=OLD.parent/'geometry/正式/留组.csv'
SHIFTS=(0,150,300,450)
def specs(a):
    fits=[r for r in read(GEOM) if r['held']=='future']
    models={}
    for label in ('body','world','both'):
        rows=[r for r in fits if r['mode']==label and r['ntrain']=='8']
        pars={tuple(float(r[k]) for k in ('bx','by','wx','wy')) for r in rows}
        require(len(rows)==8 and len(pars)==1,'fit')
        models[label]=np.array(pars.pop())
    z=np.zeros(2);p=models['both']
    b,w=p[:2],p[2:]
    return dict(gap120=Frame(z,z),half=Frame(z,z,angle=a*.5),
         body=Frame(models['body'][:2],z),world=Frame(z,models['world'][2:]),
         mix=Frame(b,w),b=Frame(b,z),w=Frame(z,w),smooth=Frame(b*.5,w*.5),flatG=Frame(b,w,flat=True))

def piece(arg):
    shift,case=arg
    k,r,a,perm,rows,_=case
    z,state,_=ref.plant.predict(k,r,a,set())
    require(digest(z['history'],z['mit'])==next(x['forecast'] for x in read(ref.OLD) if x['clip']==rows[0][0]),'baseline')
    w=state['world']
    m=w.model
    np.testing.assert_array_equal(m.opt.gravity,G)
    ids=ref.rec.sim.verify_model(m,ref.AXES)
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt=r['send_ns'];j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    out=[];sums=[]
    for name,row in rows:
        on,off=map(int,[row['start_ns'],row['stop_ns']])
        for i in offsets(it,on,off,shift):
            b=int(it[i]);grid=b+np.arange(960)*STEP
            for t,limit in ((jt,4),(tx,4),(it,10)):
                left,right=t.searchsorted([it[i-24]-8*MS,b+480*MS])
                require(0<left<right<len(t) and 0<np.diff(t[left-1:right+1]).min()<=np.diff(t[left-1:right+1]).max()<=limit*MS,'gap')
            raw,lag=[arm_tape(key,b,grid,tx,u,None,None) for key in ('record','wheel55')]
            np.testing.assert_array_equal(lag[:,:12],raw[:,:12])
            np.testing.assert_array_equal(lag[11:,12:],raw[:-11,12:])
            prior=base[shift,name,b,'gap120']
            require(prior['command']==digest(grid,raw),'tape')
            p=jt.searchsorted(b,'right')-1
            hist=slice(i-24,i+1)
            first=jt.searchsorted(it[i-24],'right')-1
            block=j[first:p+1];clock=jt[first:p+1]
            for model,f in models.items():
                m.opt.gravity[:]=f.g
                obs=f.sensor(imu[hist])
                with patch.object(fusion,'increment',f.delta):
                    velocities,gaps,h=material(w,ids,it[hist],obs,clock,block)
                d,_=ref.dr.s.initialize(w,ids,obs[-1],*block[-1].T,1)
                d.qvel[:3]=velocities['gap120']
                mj.mj_forward(m,d);d.qacc_warmstart[:]=0.
                for extra in ([False,True] if model in ('half','mix','smooth') else [False]):
                    arm=model+('55' if extra else '')
                    tape=lag if extra else raw
                    x,tau=replay(w,d,tape)
                    trace=digest(x,tau)
                    if arm in ('gap120','half'):
                        old=base[shift,name,b,arm]
                        require(h==old['history'] and trace==old['trace'],'physical trace '+name+' '+arm)
                    x=f.restore(x)
                    np.testing.assert_allclose(x[0,3:7],imu[i,[9,6,7,8]]/np.linalg.norm(imu[i,6:10]),rtol=0,atol=1.e-12)
                    np.testing.assert_allclose(x[0,7:10],imu[i,3:6],rtol=0,atol=1.e-12)
                    key=dict(shift=shift,session='D' if k=='D1' else 'C',clip=name,ms0=(b-on)/MS,seed_ns=b,arm=arm)
                    sums.append(dict(**key,history=h,command=prior['command'],tape=digest(grid,tape),trace=trace,observed=digest(x),
                        gap_mm=1e3*np.ptp(gaps),vx=d.qvel[0],vy=d.qvel[1],vz=d.qvel[2],gx=f.g[0],gy=f.g[1],gz=f.g[2]))
                    with patch.object(ref,'PERIODS',(40,120,240,480)):
                        metrics=ref.compare(dict(**key,b_ns=b,skip=0),jt,j,it,imu,grid,x)
                    for q in metrics:
                        ix,ticks=sample(jt,b,b+q['ms']*MS,grid)
                        parts=energy(x[ticks,10:14]-j[ix,:4,0])
                        require(abs(parts.pop('hip')-q['hip'])<1e-12,'axis projection')
                        q.update(parts)
                        out.append(q)
    print(k,shift,len(sums),flush=True)
    return out,sums

def run(dest,n):
    global models,base
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    items=list(cases())
    params,_=fit(min([i for i in items if i[0]!='D1'],key=lambda i:int(i[4][0][1]['start_ns'])))
    models=specs(params['att'][0])
    base={(int(r['shift']),r['clip'],int(r['seed_ns']),r['arm']):r for r in read(CLOCK) if r['arm'] in ('half','gap120')}
    require(len(base)==880,'reference')
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        runs=list(pool.map(piece,[(t,x) for t in SHIFTS for x in items]))
    dest.mkdir()
    for i,name in enumerate(['逐窗','摘要']):
        rows=[r for s in runs for r in s[i]]
        require(len(rows)==440*12*(4 if i==0 else 1),'coverage')
        dump(dest/(name+'.csv'),rows)
    filt=lambda p:[r for r in read(p) if r['arm'] in ('gap120','half')]
    for orig,new in zip(filt(OLD/'缩放/逐窗.csv'),filt(dest/'逐窗.csv'),strict=True):
        require(orig.items()<=new.items(),'previous scores')
    put(dest/'方案.json',dict(parent=PIN,mujoco=mj.__version__,models={k:dict(b=f.body.tolist(),w=f.world.tolist(),g=f.g.tolist()) for k,f in models.items()},
        inputs=[i[-1] for i in items],hashes={p.name:sha(p) for p in (CLOCK,GEOM,Path(__file__),Path(__file__).with_name('frame.py'),HERE/'plan.md')}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
