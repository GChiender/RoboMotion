"""Score earlier session B without adapting a model or feeding back observations after initialization."""
from .dynamics import *
from .metrics import span,yaw
from .clock_b import lateral,PINS
from s2r_transfer.sessions import BASE as DATA
from s2r_contactbias import experiment
from s2r_hipphase.plant_run import vertical
import json
ARMS=('gap120','half','body','world','mix','smooth','half55','mix55','smooth55')
LANES=[('cmd','cmd_t','cmd_mono_ns',50),('imu','raw_imu_send_ns','raw_imu_mono_ns',10),
       ('mit','raw_target_send_ns','raw_target_mono_ns',4),('feedback','send_ns','mono_ns',4)]
def segments(r,spans):
    t,u=r['raw_target_send_ns'],r['raw_target']
    require(not r['err_num'].any() and np.all(np.diff(u[:,:,6],axis=0)%200==1),'feedback or MIT counter')
    jt,j=r['send_ns'],r['state']
    out=[]
    for name,on,off in spans:
        c=r['cmd'][(r['cmd_t']>=on)&(r['cmd_t']<off)]
        meta=dict(clip=name,on=on,off=off,direction='left' if c[0,1]>0 else 'right',peak=np.max(abs(c[:,1])))
        gaps=[]
        for k,board,host,limit in LANES:
            d,h=span(r[board],r[host],on-140*MS,off,limit)
            meta[k+'_ms']=d;meta[k+'_host_ms']=h
            if h>20 and k!='cmd':gaps.append(k)
        meta['late_host']='+'.join(gaps)
        a,b=t.searchsorted([on,off])
        kd=u[a:b,3::4,4]
        require((kd==kd[:,:1]).all() and np.isin(kd,[3,5]).all(),'mixed control')
        active=np.flatnonzero(kd[:,0]==3)
        require(0<active[0] and active[-1]+1<len(kd) and (np.diff(active)==1).all(),'one pulse')
        start=int(t[a+active[0]]);stop=int(t[a+active[-1]+1])
        meta.update(start=start,stop=stop,cmd_ms=(off-on)/MS,lead_ms=(start-on)/MS,
            walk_ms=(stop-start)/MS,tail_ms=(off-stop)/MS)
        for label,lo,hi in [('before',on,start),('on',start,stop),('after',stop,off)]:
            w=j[(jt>=lo)&(jt<hi)]
            meta[label+'_wheel']=float(np.max(abs(w[:,3::4,1])))
            meta[label+'_leg']=float(np.max(np.ptp(w[:,np.arange(16)%4!=3,0],axis=0)))
        out.append(meta)
    return out

def job(args):
    spec,kind,shift=args
    name=spec['clip']
    on,off=(spec['on'],spec['off']) if kind=='cmd' else (spec['start'],spec['stop'])
    w=world;ids=ref.rec.sim.verify_model(w.model,ref.AXES)
    indices=offsets(it,on,off,shift) if shift>=0 and on+shift*MS<off else []
    if shift<0:indices=[it.searchsorted(on)]
    out=[];details=[]
    for i in indices:
        b=int(it[i])
        duration=(off-b)//MS if shift<0 else 480
        grid=b+np.arange(duration*2)*STEP
        raw,lag=[arm_tape(key,b,grid,tx,u,None,None) for key in ('record','wheel55')]
        np.testing.assert_array_equal(lag[:,:12],raw[:,:12])
        np.testing.assert_array_equal(lag[11:,12:],raw[:-11,12:])
        hist=slice(i-24,i+1)
        first=jt.searchsorted(it[i-24],'right')-1
        end=jt.searchsorted(b,'right')
        block=j[first:end];clock=jt[first:end]
        for arm in ARMS:
            f=models[arm.removesuffix('55')]
            w.model.opt.gravity[:]=f.g
            observed=f.sensor(imu[hist])
            with patch.object(fusion,'increment',f.delta):
                velocity,gaps,h=material(w,ids,it[hist],observed,clock,block)
            d,_=ref.dr.s.initialize(w,ids,observed[-1],*block[-1].T,1)
            d.qvel[:3]=velocity['gap120']
            mj.mj_forward(w.model,d);d.qacc_warmstart[:]=0.
            tape=lag if arm.endswith('55') else raw
            x,tau=replay(w,d,tape)
            trace=digest(x,tau)
            x=f.restore(x)
            key=dict(session='B',clip=name,direction=spec['direction'],window=kind,shift=shift,arm=arm,seed_ns=b,ms0=(b-on)/MS)
            details.append(dict(**key,command=digest(grid,raw),tape=digest(grid,tape),history=h,trace=trace,
                gap_mm=1e3*np.ptp(gaps),z_min=x[:,2].min(),z_max=x[:,2].max(),duration=duration))
            with patch.object(ref,'PERIODS',(duration,) if shift<0 else (40,120,240,480)):
                metrics=ref.compare(dict(**key,b_ns=b,skip=0),jt,j,it,imu,grid,x)
            for q in metrics:
                end_ns=b+q['ms']*MS
                ix,ticks=sample(jt,b,end_ns,grid)
                parts=energy(x[ticks,10:14]-j[ix,:4,0]);parts.pop('hip')
                ii,ik=sample(it,b,end_ns,grid)
                sx=x[np.r_[0,ik]][:,[4,5,6,3]]
                rx=imu[np.r_[i,ii],6:10]
                diff=np.degrees(np.arccos(np.clip((vertical(sx)*vertical(rx)).sum(1),-1,1)))
                w0,w1=spec['start'],spec['stop']
                q.update(parts,observed_yaw=yaw(rx)[-1],replayed_yaw=yaw(sx)[-1],peak_deg=diff.max(),
                    overlap_ms=max(0,min(end_ns,w1)-max(b,w0))/MS)
                out.append(q)
    print(name,kind,shift,len(details),flush=True)
    return out,details

def run(dest,n,cal=HERE/'物理'):
    global world,models,jt,j,it,imu,tx,u
    config=json.loads((cal/'方案.json').read_text())
    require(sha(cal/'方案.json')=='03aee3f96cf520886bf176ea958231109f0c68201cb79b57d1b1590ba9bb0dc7','not the frozen transform')
    models={}
    for name,data in config['models'].items():
        f=Frame([0.,0.],[0.,0.])
        f.body=np.array(data['b']);f.world=np.array(data['w']);f.g=np.array(data['g'])
        models[name]=f
    k,r,a,_,rows,_=next(iter(cases()))
    z,state,_=ref.plant.predict(k,r,a,set())
    require(digest(z['history'],z['mit'])==next(x['forecast'] for x in read(ref.OLD) if x['clip']==rows[0][0]),'reference')
    world=state['world']
    r,spans=lateral()
    seg=segments(r,spans)
    perm=ref.rec.order(r['joint_names'],a['names'])
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt=r['send_ns'];j=np.stack([r['q'][:,perm],r['dq'][:,perm]],axis=2)
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:
        res=list(pool.map(job,[(s,p,o) for o in (-1,*SHIFTS) for p in ('cmd','walk') for s in seg]))
    dest.mkdir()
    dump(dest/'动作.csv',seg)
    for i,name in enumerate(['逐窗','轨迹']):
        rows=[r for part in res for r in part[i]]
        dump(dest/(name+'.csv'),rows)
    put(dest/'方案.json',dict(parent=PIN,model=sha(cal/'方案.json'),inputs={str(p.relative_to(DATA)):v for p,v in PINS.items()},
        hashes={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('clock_b.py'),Path(__file__).with_name('metrics.py'),HERE/'跨录制.md')}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
