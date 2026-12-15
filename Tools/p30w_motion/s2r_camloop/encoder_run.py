"""Re-run SR9 unchanged. Synthetic measurements never enter the rollout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from s2r_crossdepth import phase_run as prior
from s2r_crossdepth.phase_hub import rotations, interpolate, proxy
from s2r_crossdepth.phase_run import require, sha, real, sample, STEP, WHEELS, output
from .encoder import MS,FIT,V,Q,quant,cumulative,smooth,angles,valid,shifted,thin
from .encoder_clock import diagnose,calibrate

OLD=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_crossdepth/phase'
MANIFEST='93d9c00f1a35263104b65cc003a195ceeef7f125828f8a19a93ba7089233e3c9'
def check():
    prior.check()
    path=OLD/'SHA256SUMS'
    require(sha(path)==MANIFEST,'baseline')
    for line in path.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(Path(p))==h,p)

def section(t,on,off):
    return slice(t.searchsorted(on),t.searchsorted(off))

def data(name,r,a,on,off):
    index=prior.base.order(r['joint_names'],a['names'])
    joint,stamp=r['send_ns'],r['raw_imu_send_ns']
    ix=section(joint,on,off)
    ii=section(stamp,on,off)
    q,v=[r[k][ix][:,index] for k in ('q','dq')]
    t,it,imu=joint[ix],stamp[ii],r['raw_imu'][ii]
    clocks,diff,scores=diagnose(name,a['names'],t,q,v,it,imu)
    bias=np.median(r['dq'][section(joint,on-500*MS,on-40*MS)][:,index],axis=0)
    return dict(t=t,q=q,v=v,it=it,imu=imu,bias=bias,index=index,scores=scores,clock=clocks,diff=diff)

def observation(grid,history,t,it,cfg):
    def read(ts,delay=0):
        require(delay>=0,'future lookup')
        return sample(grid,history,ts-int(delay*MS),STEP)
    x=read(t)
    y=read(it)
    l,g=cfg['lag_ms']['legs'],cfg['lag_ms']['imu']
    origin=np.array(cfg['origin'])
    # No usable wheel q during calibration. Do not infer a wheel lag from the other joints.
    q=quant(read(t,max(0,-l))[:,10:22],Q,origin)
    v=np.c_[read(t,max(0,l))[:,26:38],x[:,38:]]
    quat=read(it,max(0,-g))[:,3:7]
    gyro=read(it,max(0,g))[:,7:10]
    return x,y,q,quant(v,V),quat,gyro

def compare(name,r,a,d,grid,z,cfg):
    t,it,q,v,imu=(d[k] for k in ('t','it','q','v','imu'))
    x,y,qp,vp,quat,gyro=observation(grid,z['history'],t,it,cfg)
    result=[]
    def compare_axis(axis,pos,rate,raw,rawv,obs,obsv,clock,n,kind,ok):
        dt=(clock[n:]-clock[:-n])*1e-9
        def internal(p,speed):
            if p is None or not ok.any():return None
            ds=cumulative(clock,speed[:,None],10 if n==4 else 4)[:,0]
            return real.rms(((p[n:]-p[:-n]-(ds[n:]-ds[:-n]))/dt)[ok])
        def err(v,s):return real.rms(v-s) if v is not None else None
        result.append(dict(clip=name,axis=axis,kind=kind,n=len(clock),usable=int(ok.sum()),
            rate_grid_error=(float(np.max(abs(rate-quant(rate,V[j])))) if kind!='imu' else None),
            q_grid_error=(float(np.max(abs(pos-quant(pos,Q,cfg['origin'][j])))) if kind=='leg' else None),
            raw_pos_rmse=err(raw,pos) if kind=='leg' else None,obs_pos_rmse=err(obs,pos) if kind=='leg' else None,
            raw_rate_rmse=err(rawv,rate),obs_rate_rmse=err(obsv,rate),
            board_rads=internal(pos,rate),raw_rads=internal(raw,rawv),obs_rads=internal(obs,obsv)))
    windows=valid(q,10)
    for j,axis in enumerate(a['names']):
        compare_axis(axis,q[:,j],v[:,j],x[:,10+j] if j<12 else None,x[:,26+j],
                     qp[:,j] if j<12 else None,vp[:,j],t,10,'leg' if j<12 else 'wheel',windows[:,j])
    θ,base,pred=[angles(rotations(z)) for z in (imu[:,[9,6,7,8]],y[:,3:7],quat)]
    for j,axis in enumerate(('imu_x','imu_y','imu_z')):
        compare_axis(axis,θ[:,j],imu[:,3+j],base[:,j],y[:,7+j],pred[:,j],gyro[:,j],it,4,'imu',np.ones(len(it)-4,bool))
    return result

def integrated_pose(t,quat,gyro):
    pose=np.empty(quat.shape,dtype=np.float64)
    pose[0]=quat[0]/np.linalg.norm(quat[0])
    for i,dt in enumerate(np.diff(t)):
        pose[i+1]=pose[i]
        mj.mju_quatIntegrate(pose[i+1],.5*(gyro[i]+gyro[i+1]),dt*1e-9)
    return pose

def geometry(name,r,d,grid,z,cfg,offset,on):
    joint,tick=r['send_ns'],r['raw_imu_send_ns']
    l=joint.searchsorted(on)
    h=joint.searchsorted(int(prior.base.source(name)['cutoff_ns']),'right')
    last=joint.searchsorted(on-40*MS)
    prior_rows=[row for row in real.load_rows(OLD/'正式/几何.csv') if row['clip']==name and float(row['arm'])==0]
    geom=[]
    extra=[]
    phases=[]
    for stage,lo,hi in [('hold',l,h),('quiet',last-(h-l),last)]:
        t=joint[lo:hi]
        start,stop=tick.searchsorted(t[0])-1,tick.searchsorted(t[-1])+1
        it=tick[start:stop]
        require(lo>=12 and start>=0 and stop<=len(tick) and np.all((np.diff(it)>0)&(np.diff(it)<=10*MS)),'clock')
        idx=d['index']
        q=r['q'][lo:hi][:,idx[:12]]
        v=r['dq'][lo-12:hi][:,idx]
        w=v[12:,12:]
        imu=r['raw_imu'][start:stop]
        quat=imu[:,[9,6,7,8]]
        br=interpolate(it,quat,t)
        from_rate=q[0]+cumulative(t,v[12:,:12])
        by_gyro=interpolate(it,integrated_pose(it,quat,imu[:,3:6]),t)
        bias=np.array(cfg['bias'])
        def residue(q,v,rot):return proxy(t,q-offset,v,rot)['residual']
        if stage=='quiet':
            c=r['cmd_t']
            require(not r['cmd'][c.searchsorted(t[0],'right')-1:c.searchsorted(t[-1],'right')].any()
                and np.max(abs(w))<=.05,'quiet control')
        truth=residue(q,w,br)
        board={'board':truth,'int_leg':residue(from_rate,w,br),'int_gyro':residue(q,w,by_gyro),
               'int_both':residue(from_rate,w,by_gyro),'minus_bias':residue(q,w-bias[12:],br)}
        x,y,qm,vm,qimu,_=observation(grid,z['history'],joint[lo-12:hi],it,cfg)
        raw=x[12:,10:22]
        speed=x[12:,38:]
        code=vm[12:,12:]
        rot=rotations(x[12:,3:7])
        regular=interpolate(it,y[:,3:7],t)
        delayed=interpolate(it,qimu,t)
        qm=qm[12:]
        sim={'raw':residue(raw,speed,rot),'imu_clock':residue(raw,speed,regular),
             'q_grid':residue(qm,speed,rot),'v_grid':residue(raw,code,rot),
             'grid_clock':residue(qm,code,regular),'observe':residue(qm,code,delayed),
             'plus_bias':residue(qm,code+bias[12:],delayed)}
        for n in (3,5,11):
            board['board_mean'+str(n)]=residue(q,smooth(v[:,12:],n)[12:],br)
            sim['obs_mean'+str(n)]=residue(qm,smooth(vm[:,12:],n)[12:],delayed)
        if stage=='hold':
            # Offline same-record diagnostic only. Analysis may read later board packets.
            u=shifted(joint[lo-12:hi+12],r['dq'][lo-12:hi+12][:,idx[:12]],cfg['lag_ms']['legs'])[12:-12]
            g=shifted(tick[start-4:stop+4],r['raw_imu'][start-4:stop+4,3:6],cfg['lag_ms']['imu'])[4:-4]
            pose=interpolate(it,integrated_pose(it,quat,g),t)
            rebuilt=q[0]+cumulative(t,u)
            controls={'int_aligned':residue(rebuilt,w,pose),'leg_aligned':residue(rebuilt,w,br),
                      'gyro_aligned':residue(q,w,pose)}
            for n in (1,2,5,10):
                for condition,aq,av,ar in [('board',q,w,br),('raw',raw,speed,rot),('observe',qm,code,delayed)]:
                    trial=residue(thin(t,aq,n),thin(t,av,n),ar)
                    if n==1:np.testing.assert_allclose(trial,board['board'] if condition=='board' else sim[condition])
                    controls[condition+str(n)]=trial
            rng=np.random.default_rng(307117)
            for i,shift in enumerate(rng.uniform(-.5,.5,(32,12))):
                jitter=quant(raw,Q,np.array(cfg['origin'])+Q*shift)
                changed=residue(jitter,code,delayed)
                phases.append(dict(clip=name,index=i,rms=real.rms(changed),err=real.rms(changed-truth)))
            for j,axis in enumerate(WHEELS):
                extra.append(dict(clip=name,axis=axis,**{k:real.rms(v[:,j]) for k,v in controls.items()}))
        for j,axis in enumerate(WHEELS):
            if stage=='hold':
                row,=[x for x in prior_rows if x['axis']==axis]
                require(float(row['residual_real'])==real.rms(truth[:,j])
                    and float(row['residual_sim'])==real.rms(sim['raw'][:,j]),'baseline mismatch')
            info=dict(clip=name,stage=stage,axis=axis,n=len(t),start=int(t[0]),stop=int(t[-1]))
            for key,val in {**board,**sim}.items():
                info[key]=real.rms(val[:,j])
                info[key+'_err']=real.rms((val-truth)[:,j])
            geom.append(info)
    return geom,extra,phases

def run(job):
    case,cfg=job
    key,r,a,parts=prior.split(case)
    z,_,grid,receipt,_,offset=prior.solve(key,r,a,0.)
    receipt0,=[x for x in real.load_rows(OLD/'正式/运行.csv') if x['key']==key and float(x['arm'])==0]
    require(all(str(v)==receipt0[k] for k,v in receipt.items()),'altered simulation')
    out={'复演':[receipt],'差分':[],'时钟':[],'逐轴':[],'闭合':[],'降频':[],'相位':[]}
    for name,on,off in parts:
        d=data(name,r,a,on,off)
        out['时钟']+=d['clock']
        out['差分']+=d['diff']
        out['逐轴']+=compare(name,r,a,d,grid,z,cfg)
        if case is not None:
            g,e,p=geometry(name,r,d,grid,z,cfg,offset,on)
            out['闭合']+=g
            out['降频']+=e
            out['相位']+=p
    print(key,receipt['steps'],flush=True)
    return out

def main(dest):
    check()
    jobs,_=prior.records()
    cases=[prior.extract(*job) for job in jobs]
    fit={k:data(k,r,a,on,off) for k,on,off,r,a,*_ in cases if k in FIT}
    cfg=calibrate(fit)
    print(cfg['lag_ms'],flush=True)
    with ProcessPoolExecutor(4) as pool:
        bundle=list(pool.map(run,[(case,cfg) for case in cases+[None]]))
    rows={k:sum([d[k] for d in bundle],[]) for k in bundle[0]}
    require([len(rows[k]) for k in ('复演','差分','时钟','逐轴','闭合')]==[9,1140,228,228,64],'coverage')
    dest.mkdir(parents=True,exist_ok=False)
    for k,v in rows.items():output(dest,k,v)
    (dest/'冻结.json').write_text(json.dumps(dict(parent=MANIFEST,fit=FIT,**cfg),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
