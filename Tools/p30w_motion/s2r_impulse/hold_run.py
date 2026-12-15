"""Fork SR9 before each C pulse. Only replay in offline MuJoCo."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from s2r_driveclock.plant import predict,sample,replay,held,mode,STEP,WHEELS
from s2r_driveclock.recording import MS,sim,src,sha,real,require,records,extract,NAMES
from s2r_driveclock.metrics import output
from .hold_summary import overview
from .hold import isolate,share,crossing,verify_contacts,project

OLD=real.ROOT/'unit_tests/task_p30w_s2r_driveclock'
PIN='564ab0fb6aa85b5be44f6574b5a7b5fa2325b3a5b27dca83f18c446fe3149275'
LAG=np.repeat([4*MS,0],[4,12]).astype('int64')
PREV=OLD/'main/验证'


def previous():
    manifest=OLD/'SHA256SUMS'
    require(sha(manifest)==PIN and sha(src.URDF)==src.SHA,'driveclock or URDF changed')
    signed={p:d for d,p in [s.split('  ',1) for s in manifest.read_text().splitlines()]}
    for p in [PREV/'动作.csv',PREV/'轴表.csv',PREV/'汇总.json',
              *sorted((Path(__file__).parents[1]/'s2r_driveclock').glob('*.py'))]:
        require(sha(p)==signed[str(p.relative_to(real.ROOT))],str(p))
    return ({r['clip']:r for r in real.load_rows(PREV/'动作.csv')},
            {(r['clip'],r['axis']):r for r in real.load_rows(PREV/'轴表.csv')})


def replay_checked(world,snap,controls,dim,geoms,local=None,probe=None):
    """Inspect contact dimensions at every simulated step, including the first."""
    m=world.model
    require(m.npair==0 and m.geom_condim[0]==3 and (m.geom_condim[geoms]==1).all(),'ground')
    contact=[]
    measures=[]
    wi=np.asarray(world.vi)[-4:]
    ji=m.dof_jntid[wi]
    lookup=np.full(m.ngeom,-1,dtype=int)
    lookup[geoms]=np.arange(4)
    scratch=np.zeros(6)
    constraint=np.empty((len(controls),4))
    def check(i,d):
        contact.append((d.contact.geom.copy(),d.contact.dim.copy()))
        if probe is not None:
            constraint[i]=d.qfrc_constraint[wi]
            j=lookup[d.contact.geom[:,1]]
            f=np.zeros((d.ncon,3))
            for k in range(d.ncon):
                mj.mj_contactForce(m,d,k,scratch)
                f[k]=scratch[:3]
            measures.append((np.full(len(j),i),j,d.xaxis[ji[j]],d.contact.pos-d.xanchor[ji[j]],
                d.contact.frame.reshape(-1,3,3).copy(),f))
    normal=set(range(4)) if dim==1 else set()
    if local is not None:
        require(dim==3 and local in range(4),'local intervention')
        normal={local}
        target=geoms[local]
        previous=int(m.geom_priority[target])
        m.geom_priority[target]=int(m.geom_priority[0])+1
    m.geom_condim[0]=dim
    try:
        history,tau=replay(world,snap,controls,monitor=check)
    finally:
        m.geom_condim[0]=3
        if local is not None:m.geom_priority[target]=previous
    ids,dims=(np.concatenate(p,axis=0) for p in zip(*contact))
    verify_contacts(ids,dims,geoms,normal)
    if probe is not None:
        step,index,axis,arm,frame,forces=[np.concatenate(v) for v in zip(*measures)]
        result=np.zeros((len(controls),4,2))
        np.add.at(result,(step,index),project(axis,arm,frame,forces))
        np.testing.assert_allclose(result.sum(axis=2),constraint,rtol=1e-9,atol=1e-10)
        for j in normal:require(not result[:,j,1].any(),'unexpected tangential torque')
        for j,ax in enumerate(WHEELS):
            probe.append(dict(axis=ax,normal_rms=real.rms(result[:,j,0]),
                tangent_rms=real.rms(result[:,j,1]),motor_rms=real.rms(tau[:,j+12]),
                closure_peak=float(np.max(abs(result[:,j].sum(axis=1)-constraint[:,j]))),
                moment_sha=real.fingerprint(result[:,j],constraint[:,j])))
    return history,tau,ids


def deltas(raw,tape,anchor,clock,mt,order,on):
    board=raw['raw_target'][:,order,:6]
    prior=board[mt.searchsorted(on)-1]
    current=held(mt,board,clock,LAG)
    require((current[:,:12,1:]==prior[:12,1:]).all() and
            (current[:,12:]==prior[12:]).all() and
            (anchor[:12,1:]==prior[:12,1:]).all(),'changing gains or wheel commands')
    arrived=mt[mt.searchsorted(clock[:,None]-LAG,'right')-1]>=on
    result=np.broadcast_to(anchor,tape.shape).copy()
    result[:,12:]=current[:,12:]
    result[:,:12,0]+=np.where(arrived[:,:12],current[:,:12,0]-prior[:12,0],0.)
    return result


def score(stamps,on,cutoff,obs,vel,quiet,j,fields):
    x=vel[:,j]
    mask=stamps>=on
    c=crossing(stamps,x,on,cutoff)
    weak=crossing(stamps,x,on,cutoff,-quiet[j])
    strong=crossing(stamps,x,on,cutoff,quiet[j])
    return dict(**fields,axis=WHEELS[j],samples=int(mask.sum()),
        first_ms=c[0] if c else None,confirm_ms=c[1] if c else None,hit=int(c is not None),
        robust=int(weak is not None),possible=int(strong is not None),pre_abs_max=float(quiet[j]),
        peak=float(np.max(np.abs(x[mask]))),rms=real.rms(x[mask]),rmse=real.rms((vel-obs)[mask,j]))


def run(case):
    key,on,off,r,a,perm,_,_=case
    baseline,edges=previous()
    before=a['t'][0]
    i0=int((on-before)//STEP)
    z,state,prior_ns=predict(key,r,a,{i0})
    sig=baseline[key]
    require(real.fingerprint(z['history'])==sig['state_sha'] and real.fingerprint(z['mit'])==sig['mit_sha']
            and real.fingerprint(r['cmd_t'],r['cmd'])==sig['command_sha'] and int(sig['seed_ns'])==prior_ns
            and int(sig['on_ns'])==on,'simulation identity')
    world=state['world']
    snap=state[i0]
    geoms=sim.verify_model(world.model,a['names'])
    mt,st=r['raw_target_send_ns'],r['send_ns']
    ix=(mt>=on-500*MS)&(mt<=off+180*MS)
    tx=mt[ix]
    native=sample(z['tick'],z['mit'][:,12:,4],tx,10*MS)
    rb=mode(tx,r['raw_target'][ix][:,perm[-4:],4],on,off,4*MS)
    sb=mode(tx,native,on,off,4*MS)
    cutoff=min(rb[0],sb[0])
    grid=before+np.arange(len(z['history']))*STEP
    end=grid.searchsorted(cutoff,'right')
    clock=grid[i0:end]
    commands=held(z['tick'],z['mit'],grid[i0-1:end],LAG)
    anchor,tape=commands[0],commands[1:]
    measured=deltas(r,tape,anchor,clock,mt,perm,on)
    require(on-STEP<clock[0]<=on and clock[-1]<=cutoff<clock[-1]+STEP,'bounds')
    pre=(st>=on-500*MS)&(st<on)
    tiny=st.searchsorted(on)-1
    times=st[tiny:st.searchsorted(cutoff,'right')]
    data=r['dq'][:,perm[-4:]]
    quiet=np.max(np.abs(data[pre]),axis=0)
    obs=data[tiny:tiny+len(times)]
    old=sample(grid,z['history'][:,38:],times[:1],STEP)
    require(quiet.max()<.05 and (times[1:]>=clock[0]).all(),'quiet support')
    rows=[]
    history=[]
    attribution=[]
    local_arms=[]
    moments=[]
    def record(fields,values):
        rows.extend(score(times,on,int(times[-1]),obs,values,quiet,j,fields) for j in range(4))
    record(dict(clip=key,source='board',dim=0,mask=-1),obs)
    for source,controls,size in [('SR9',tape,16),('relative',measured,8)]:
        for dim in (3,1):
            squared=[]
            for mask in range(size):
                cmd=isolate(controls,anchor,mask if size==16 else mask|8)
                forces=[] if mask==size-1 else None
                h,torque,ids=replay_checked(world,snap,cmd,dim,geoms,probe=forces)
                if forces:moments.extend(dict(clip=key,source=source,isolated='none' if dim==3 else 'all',**v) for v in forces)
                if dim==3 and source=='SR9' and mask==15:
                    np.testing.assert_array_equal(h,z['history'][i0:end])
                v=np.vstack([old,sample(clock,h[:,38:],times[1:],STEP)])
                squared.append((v[1:]**2).mean(axis=0))
                tag=dict(clip=key,source=source,dim=dim,mask=mask)
                history.append(dict(**tag,start_ns=int(clock[0]),end_ns=int(clock[-1]),
                  n=len(clock),contacts=len(ids),peak_ff_Nm=float(np.max(np.abs(cmd[:,12:,2]))),
                  torque_peak_Nm=float(np.max(np.abs(torque[:,12:]))),
                  min_body_z=float(h[:,2].min()),max_body_z=float(h[:,2].max()),
                  cmd_sha=real.fingerprint(cmd),state_sha=real.fingerprint(h),torque_sha=real.fingerprint(torque)))
                record(tag,v)
            terms=share(squared)
            for j,ax in enumerate(WHEELS):
                attribution.append(dict(clip=key,source=source,dim=dim,axis=ax,
                    zero=squared[0][j],all_on=squared[-1][j],hip=terms[0,j],thigh=terms[1,j],
                    calf=terms[2,j],wheel_ff=terms[3,j] if size==16 else None))
        for local,ax in enumerate(WHEELS):
            forces=[]
            h,torque,ids=replay_checked(world,snap,controls,3,geoms,local,forces)
            moments.extend(dict(clip=key,source=source,isolated=ax,**value) for value in forces)
            v=np.vstack([old,sample(clock,h[:,38:],times[1:],STEP)])
            local_tag=dict(clip=key,source=source,isolated=ax,n=len(clock),contacts=len(ids),
                  cut_contacts=int((ids[:,1]==geoms[local]).sum()),
                  cmd_sha=real.fingerprint(controls),state_sha=real.fingerprint(h),torque_sha=real.fingerprint(torque))
            local_arms.extend(score(times,on,int(times[-1]),obs,v,quiet,j,local_tag) for j in range(4))
    for label,source,mask in [('real','board',-1),('sim','SR9',15)]:
        for row in rows:
            if row['source']!=source or row['mask']!=mask or row['dim']==1:continue
            ref=edges[key,row['axis']]
            if row['hit']:
                require(ref[label+'_phase']=='hold' and
                        abs(float(ref[label+'_motion_ms'])-row['first_ms'])<1e-9,'prior edge')
    receipt=dict(clip=key,on_ns=on,cutoff_ns=cutoff,real_last5_ns=rb[0],sim_last5_ns=sb[0],
        real_first3_ns=rb[1],sim_first3_ns=sb[1],seed_ns=prior_ns,start_ns=before,
        sim_sha=sig['state_sha'],mit_sha=sig['mit_sha'],board_velocity_sha=real.fingerprint(times,obs),
        real_max_ff=float(np.abs(measured[:,12:,2]).max()),raw_sha=real.fingerprint(mt,r['raw_target']),seed_sha=real.fingerprint(snap.qpos,snap.qvel))
    print(key,len(history),len(clock),len(times)-1,len(rows),flush=True)
    return rows,history,attribution,receipt,local_arms,moments


def main(dest):
    jobs,raw=records()
    cases=[extract(*j) for j in jobs]
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(run,cases))
    rows,history,active=(sum((m[k] for m in results),[]) for k in range(3))
    clips=[m[3] for m in results]
    localized=sum((m[4] for m in results),[])
    moments=sum((m[5] for m in results),[])
    require(len(localized)==256 and len(moments)==384,'local coverage')
    dest.mkdir(parents=True,exist_ok=False)
    require(len(history)==384 and len(rows)==1568 and len(active)==128,'coverage')
    totals,shares=overview(rows,active,localized,moments,NAMES)
    for k,v in [('汇总',totals),('分摊',shares),('逐轮',rows),('重放',history),('贡献',active),('片段',clips),('单轮接触',localized),('接触矩',moments)]:
        output(dest,k,v)
    info=dict(order=WHEELS,model='SR9',urdf=src.SHA,previous=PIN,source=raw,
              samples=len(rows),trials=len(history),steps=sum(row['n'] for row in history),
              local_trials=len(localized)//4,local_steps=sum(row['n'] for row in localized[::4]),
              independent=False,hardware=False,contact_closure_peak=max(r['closure_peak'] for r in moments),
              real_pre_max=max(r['pre_abs_max'] for r in rows),
              contrasts=[r for r in totals if r['dim'] in (0,None) or r['mask']==(15 if r['source']=='SR9' else 7)],
              shares=[r for r in shares if r['clip']=='all'])
    (dest/'摘要.json').write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
