"""Offline, private CPU-only closed-loop rollouts and fixed MIT forks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from functools import lru_cache
import sys,json
import numpy as np
import mujoco as mj
from s2r_rate.load_run import (MS,STEP,LAG,real,raw,sim,predict,require,sha,replay,output,
                              AXES,held,base,sample,pose,counter)
from s2r_crossdepth.phase_run import split
from s2r_interleave.switch_tape import validate,PLANE
from .brake import GRID,BASE,choose,hold

OLD=PLANE.parent/'switch'
HERE=OLD.parent.parent/'task_p30w_s2r_isolation/brake'
PIN='186c4adf28e2634333eb12664dc1c0c1bb2cea3459146e49259043cf35a391dc'
N=1227

def audit():
    validate()
    path=OLD/'SHA256SUMS'
    require(sha(path)==PIN and STEP==500000 and np.array_equal(LAG,np.repeat([4*MS,0],[4,12])),'source')
    for line in path.read_text().splitlines():
        h,f=line.split('  ',1)
        require(sha(real.ROOT/f)==h,f)
    return {f.name:sha(f) for f in (HERE/'plan.md',Path(__file__),Path(__file__).with_name('brake.py'))}

def rotor(w,arm):
    m=w.model
    idx=np.asarray(w.vi[12:])
    val,g=GRID[arm]
    if not np.all(m.dof_armature[idx]==val):
        m.dof_armature[idx]=val
        mj.mj_setConst(m,mj.MjData(m))
    return np.asarray(w.ai[12:]),g

def drive(arm,key,r,a,picks):
    orig=sim.prior.install
    prev=[]
    def setup(runner,*args):
        ret=orig(runner,*args)
        w=runner.world
        m=w.model
        require(not m.dof_armature[w.vi[12:]].any() and (m.actuator_gainprm[w.ai[12:],0]==1).all(),'baseline')
        prev.append(w.previous.copy())
        ids,g=rotor(w,arm)
        advance=runner._advance
        def adjusted(u,n):
            m.actuator_gainprm[ids,0]=g if hold(u[12:]) else 1.
            return advance(u,n)
        runner._advance=adjusted
        return ret
    with patch.object(sim.prior,'install',setup):
        z,state,seed=predict(key,r,a,picks)
    return z,state,seed,prev[0]

def branch(w,start,u,arm):
    ids,g=rotor(w,arm)
    k=0
    step=mj.mj_step
    def forward(m,d):
        nonlocal k
        m.actuator_gainprm[ids,0]=g if hold(u[k,12:]) else 1.
        k+=1
        step(m,d)
    with patch.object(mj,'mj_step',forward):
        x,_=replay(w,start,u)
    require(k==len(u),'fork steps')
    return x

@lru_cache(None)
def dataset():
    return split(None)

def run(job):
    arm,full,chosen=job
    key,r,a,parts=dataset()
    start=a['t'][0]
    require(start+N*20*MS<parts[2][1]<=start+(N+1)*20*MS and len(a['t'])==2611,'split')
    if not full:
        parts=parts[:2]
        a=dict(a,t=a['t'][:N])
    refs=[v for v in real.load_rows(OLD/'正式/回零.csv') if v['change']=='base'][:len(parts)]
    fork=full and arm==BASE
    picks={int((off-start)//STEP) for _,_,off in parts} if fork else set()
    z,state,seed,prev=drive(arm,key,r,a,picks)
    x=z['history']
    clock=start+np.arange(len(x))*STEP
    end=clock[-1]+STEP
    tx=np.r_[z['tick'][0]-10*MS,z['tick']]
    up=np.concatenate([prev[None],z['mit']])
    p=base.order(r['joint_names'],AXES)
    def read(k,ms):
        t=r[k]
        h=slice(*t.searchsorted([start,end]))
        y=t[h]
        require(0<np.diff(y).min() and max(np.diff(y).max(),end-y[-1],y[0]-start)<ms*MS,'gap')
        return y,h
    jt,j=read('send_ns',4)
    it,i=read('raw_imu_send_ns',10)
    mt,m=read('raw_target_send_ns',4)
    raw_u=r['raw_target'][m][:,p]
    require(counter(raw_u),'MIT counters')
    imu=r['raw_imu'][i]
    truth=np.c_[r['q'][j][:,p[:12]],r['dq'][j][:,p[12:]]]
    state_sha=real.fingerprint(x)
    mit_sha=real.fingerprint(z['mit'])
    if full and arm==BASE:
        v=next(v for v in real.load_rows(PLANE/'正式/连续.csv') if v['clip']=='D12' and v['change']=='base')
        require(state_sha==v['state_sha'] and mit_sha==v['mit_sha'] and
                real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd'])==v['command'],'original')
    sx=sample(clock,x,it,STEP)
    wy,sy,tilt=pose(it,imu,sx)
    yaw=sy-wy
    v=sample(clock,x,jt,STEP)
    e=np.c_[v[:,10:22],v[:,38:42]]-truth
    gyro=sx[:,7:10]-imu[:,3:6]
    rms=real.rms
    core=dict(arm=arm,peak=max(tilt),leg=rms(e[:,:12]),wheel=rms(e[:,12:]),gyro=rms(gyro),
              tilt_deg=rms(tilt),yaw_deg=rms(yaw))
    meta=dict(start_ns=int(start),end_ns=int(end),seed_ns=seed,imu=len(it),joint=len(jt),mit=len(mt),
              imu_max_ns=int(np.diff(it).max()),joint_max_ns=int(np.diff(jt).max()),mit_max_ns=int(np.diff(mt).max()),
              measured=real.fingerprint(jt,truth,it,imu,mt,raw_u),initial=real.fingerprint(x[0]),
              urdf=raw.SHA,command=real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd']))
    hashes=dict(prefix_state=real.fingerprint(x[:N*40]),prefix_mit=real.fingerprint(z['mit'][:2*N]))
    overall=dict(**core,end_deg=yaw[-1],yaw_peak=max(abs(yaw)),rate=rms(gyro[:,2]),state_sha=state_sha,mit_sha=mit_sha,**hashes)
    rows,axes,bins,branches=[],[],[],[]
    for rec,(clip,on,off) in zip(refs,parts,strict=True):
        stop=min(int(rec['until']),end)
        common=int(rec['common_imu_ns'])
        k,l,b=it.searchsorted([off,common,stop])
        require(clip==rec['clip'] and off==int(rec['off']) and it[l]==common and it[b-1]-common>=400*MS,'times')
        active=up[tx.searchsorted(common,'right')-1:tx.searchsorted(stop),12:]
        require(all(map(hold,active)),'displaced hold')
        err=yaw[b-1]-yaw[l]
        if arm==BASE:require(abs(err-float(rec['bias']))<1.e-9,'baseline endpoint')
        rows.append(dict(arm=arm,clip=clip,off=off,common=common,until=int(stop),last=int(it[b-1]),
                         truth=wy[b-1]-wy[l],prediction=sy[b-1]-sy[l],bias=err,
                         approach=yaw[l]-yaw[k-1],total_reset=yaw[b-1]-yaw[k-1],cumulative=yaw[b-1]))
        if not fork:continue
        step=int((off-start)//STEP)
        sl=slice(step,clock.searchsorted(stop))
        grid=clock[sl]
        im=slice(k,b)
        c=l-k
        last=it[im].searchsorted(common+400*MS,'right')-1
        jo=slice(*jt.searchsorted([off,stop]))
        for mode,u in [('policy',held(tx,up,grid,LAG)),('recorded',held(mt,raw_u[:,:,:6],grid,LAG))]:
            for v_arm in (BASE,chosen):
                f=branch(state['world'],state[step],u,v_arm)
                np.testing.assert_array_equal(f[0],x[step])
                if mode=='policy' and v_arm==BASE:np.testing.assert_array_equal(f,x[sl])
                s=sample(grid,f,it[im],STEP)
                y0,y1,til=pose(it[im],imu[im],s)
                delta=y1-y0
                js=sample(grid,f,jt[jo],STEP)
                js=np.c_[js[:,10:22],js[:,38:42]]-truth[jo]
                bad=np.flatnonzero(til>15.)
                branches.append(dict(arm=v_arm,mode=mode,clip=clip,bias=delta[-1]-delta[c],bias400=delta[last]-delta[c],
                    duration400_ms=(it[im][last]-common)/MS,peak=max(til),tilt_deg=rms(til),gyro=rms(s[:,7:10]-imu[im,3:6]),
                    leg=rms(js[:,:12]),wheel=rms(js[:,12:]),bad_ms=(it[im][bad[0]]-off)/MS if len(bad) else '',
                    start_ns=grid[0],initial=real.fingerprint(f[0]),controls=real.fingerprint(u),states=real.fingerprint(f)))
    if not full:
        print('prefix',arm,flush=True)
        return dict(**core,d7=rows[0]['bias'],d8=rows[1]['bias']),hashes,meta
    for clip,lo,hi in [('D12',start,end),('D7+D8',start,start+N*20*MS),('D9+D10',start+N*20*MS,end)]:
        jx=e[(jt>=lo)&(jt<hi)]
        for n,name in enumerate(AXES):
            axes.append(dict(arm=arm,clip=clip,axis=name,unit='rad' if n<12 else 'rad/s',rmse=rms(jx[:,n]),
                             bias=jx[:,n].mean(),peak=max(abs(jx[:,n]))))
    for lo in range(start,end,100*MS):
        hi=min(lo+100*MS,end)
        ix=(it>=lo)&(it<hi)
        jx=(jt>=lo)&(jt<hi)
        bins.append(dict(arm=arm,ms=(lo-start)/MS,until_ms=(hi-start)/MS,joints=jx.sum(),imu=ix.sum(),
            leg=rms(e[jx,:12]),wheel=rms(e[jx,12:]),gyro=rms(gyro[ix]),tilt_deg=rms(tilt[ix]),
            yaw_deg=rms(yaw[ix]),yaw_end=yaw[ix][-1],real_end=wy[ix][-1],sim_end=sy[ix][-1]))
    return [rows,[overall],axes,bins,branches],hashes,meta

def save(dest,file,data):
    with (dest/file).open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)

def main(dest):
    dest.mkdir(parents=True,exist_ok=False)
    src=audit()
    with ProcessPoolExecutor(3) as pool:
        fits=list(pool.map(run,[(arm,False,None) for arm in GRID]))
        chosen,table=choose([v[0] for v in fits])
        require(all(z[2]==fits[0][2] for z in fits),'seed')
        output(dest,'标定',table)
        locks={row['arm']:h for row,h,_ in fits}
        save(dest,'冻结.json',dict(code=src,source=PIN,chosen=chosen,groups=locks,prefix=fits[0][2],selection=sha(dest/'标定.csv')))
        print('locked',chosen,flush=True)
        full=list(pool.map(run,[(arm,True,chosen) for arm in (BASE,chosen)]))
        require(full[0][2]==full[1][2] and all(locks[k]==v[1] for k,v in zip([BASE,chosen],full)),'prefix replay')
        save(dest,'来源.json',full[0][2])
        for i,name in enumerate(('回零','连续','逐轴','百毫秒','同指令')):
            output(dest,name,full[0][0][i]+full[1][0][i])
    from .brake_report import report
    report(dest)
if __name__=='__main__':main(Path(sys.argv[1]))
