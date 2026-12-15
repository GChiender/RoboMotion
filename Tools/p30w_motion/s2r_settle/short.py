"""Causal conditional predictions on independent 200 ms integration windows; never a continuous score."""
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from .loop import a,e,p,TRAIN,TEST,load,read,require,csv_out,sha,write,timing
from .pair import PLAN,MS
from s2r_initial import state,autonomous as au
from s2r_contact import policy_closed,policy_clock

def hold(t,u,at,horizon):
    i=t.searchsorted(at)
    t=t[:i];u=u[:i]
    require(len(t)>0 and np.isfinite(u).all() and np.all(np.diff(t)>0) and
            0<at-t[-1]<=100*MS and u.shape==(i,3),'stale request')
    times=np.arange(at,at+horizon+40*MS,10*MS)
    return dict(cmd_board_ns=np.r_[t,times],cmd=np.vstack([u,np.repeat(u[-1:],len(times),axis=0)]))

def windows(t,start,end):
    first=t.searchsorted(start+1000*MS)
    last=t.searchsorted(end-1000*MS,'right')-1
    return range(first,last-9,10)

def simple(s):
    hold=np.tile(s[:,0],(10,1))
    hold[:,p.WHEELS]=s[p.WHEELS,1]
    v=hold.copy()
    v[:,p.LEGS]+=np.arange(1,11)[:,None]*.02*s[p.LEGS,1]
    return hold,v

class Reset:
    """Only retain the simulator instance; install() resets actor buffers, data and preceding targets."""
    def __init__(self):
        self.last=None
    def create(self,request,board,guard,offset,params=None):
        require(params is None and guard==1450,'model mismatch')
        if self.last is None:
            self.last,idx=e.create(request,board,guard,offset,None)
            return self.last,idx
        r=self.last
        r.ticks=(board+offset).repeat(2)+np.tile([timing.PHASE,10*MS+timing.PHASE],len(board))
        t=np.r_[r.ticks[0]+np.arange(-300,0)*10*MS,r.ticks]
        cmd,idx=au.requests(request['cmd_board_ns'],request['cmd'],t,guard*1000)
        r.shaped=policy_clock.smooth(cmd,True)[300:]
        r.walking,r.fire=policy_closed.cycle(r.shaped)
        r.filtered=r.shaped[:,2]
        r.actor=policy_closed.Instrument(r,'limited')
        return r,idx

def simulate(req,t,g,i,obs,clock,params,reset):
    previous=e.create
    if reset is not None:
        with patch.object(e,'create',reset.create):
            return e.run(req,t,g,i,clock,'both',obs)
    return e.run(req,t,g,i,clock,'both',obs,params)

def trial(job):
    inputs,out,name,side,fit=job
    raw,b=state.source(inputs,name)
    tag=a.signed(name,side)
    t=b['board']
    refs={k:Reset() for k in ('sr9','asym')}
    trace=[]; support=[];rows=[]
    for i in windows(t,*b['edges'][side]):
        at=int(t[i]);mark=dict(source=name,segment=tag,i=int(i),start_ns=at)
        try:
            pre=state.cut(raw,at)
            obs=state.estimate(pre,at,int(b['edges'][0,0]),b['order'].argsort())
            clock=timing.anchor(obs['times'],at)
            delta,first=clock
            previous=(np.arange(-5,0)*20*MS+at+delta+timing.PHASE+(0 if first else 10*MS))
            require(np.max(abs(obs['times']-previous))<500000,'nonuniform clock')
            req=hold(raw['cmd_board_ns'],raw['cmd'],at,200*MS)
        except ValueError as ex:
            support.append(dict(**mark,reason=str(ex),imu_ns=None,state_ns=None,mit_ns=None,cmd_ns=None,
                                command_changed=None,driver_crosscheck=None))
            continue
        k=req['cmd_board_ns'].searchsorted(at)
        require(max(*obs['last'],int(req['cmd_board_ns'][k-1]))<at,'causality')
        state0=pre['state'][-1,:,:2]
        zero,linear=simple(state0)
        bag=dict(start_ns=at,constant=zero,linear=linear)
        s=raw['cmd_board_ns']
        changed=bool(np.any(raw['cmd'][k:s.searchsorted(t[i+10],'right')]!=req['cmd'][k-1]))
        check=len(trace)==1
        for kind,reset in refs.items():
            params=None if kind=='sr9' else fit
            if reset.last is None:
                reset.last,_=e.create(req,t[:i+11],b['lag'],clock[0],params)
            result=simulate(req,t[:i+11],b['lag'],i,obs,clock,None,reset)
            if check:
                direct=simulate(req,t[:i+11],b['lag'],i,obs,clock,params,None)
                for key,value in direct.items():np.testing.assert_array_equal(value,result[key])
            bag[kind]=p.project(result['sim'][1:],b['order'])
            for key in ['sim','mit','ticks','fire','profile','target_index']:
                bag[kind+'_'+key]=result[key]
        truth=b['actual'][i+1:i+11]
        bag['actual']=truth;bag['board']=t[i+1:i+11];bag['gyro']=b['imu'][i+1:i+11,3:6]
        bag['gyro_initial']=obs['imu'][3:6]
        bag['command']=req['cmd'][k-1]
        for kind in ['constant','linear',*refs]:
            dif=bag[kind]-truth
            rate=bag[kind+'_sim'][1:,7:10] if kind in refs else bag['gyro_initial']
            g=rate-bag['gyro']
            for j in (0,1,4,9):
                rows.append(dict(**mark,mode=kind,horizon_ms=(j+1)*20,leg=a.rms(dif[j,p.LEGS]),
                        wheel=a.rms(dif[j,p.WHEELS]),gyro=a.rms(g[j]),passed=int(np.sum(abs(dif[j])<=p.LIMIT))))
        support.append(dict(**mark,reason='ok',imu_ns=obs['last'][2],state_ns=obs['last'][0],
                mit_ns=obs['last'][1],cmd_ns=req['cmd_board_ns'][k-1],command_changed=int(changed),driver_crosscheck=int(check)))
        trace.append(bag)
    require(len(trace)>1,'no supported history '+tag)
    file=out/(tag+'.npz')
    with file.open('xb') as f:
        np.savez_compressed(f,**{k:np.asarray([r[k] for r in trace]) for k in trace[0]},
                            joint_names=raw['joint_names'],axis_names=b['axis_names'],order=b['order'])
    return rows,support,dict(source=name,segment=tag,n=len(trace),total=len(support),file=file.name,sha256=sha(file))

def report(out,files):
    groups=defaultdict(list)
    for r in files:
        f=out/r['file']
        require(sha(f)==r['sha256'],'trace')
        with np.load(f) as z:
            arr={k:z[k]for k in z.files}
            groups[r['source']].append(arr)
    summary=[];axes=[]
    for n,zs in groups.items():
        truth=np.concatenate([z['actual'] for z in zs])
        gy=np.concatenate([z['gyro'] for z in zs])
        for name in ['constant','linear','sr9','asym']:
            errors=np.concatenate([z[name] for z in zs])-truth
            rate=np.concatenate([z[name+'_sim'][:,1:,7:10] if name in ('sr9','asym') else z['gyro_initial'][:,None] for z in zs])-gy
            for k in range(10):
                head=dict(source=n,mode=name,horizon_ms=(k+1)*20,windows=len(errors))
                rmse=np.mean(errors[:,k]**2,axis=0)**.5
                xyz=np.mean(rate[:,k]**2,axis=0)**.5
                summary.append(dict(**head,leg=a.rms(rmse[p.LEGS]),wheel=a.rms(rmse[p.WHEELS]),
                    gmax=xyz.max(),passes=int(sum(rmse<=p.LIMIT)),worst_wheel=rmse[p.WHEELS].max(),worst_leg=rmse[p.LEGS].max()))
                for axis,val,limit in zip([*zs[0]['joint_names'],'gx','gy','gz'],[*rmse,*xyz],[*p.LIMIT,.05,.05,.05],strict=True):
                    axes.append(dict(**head,axis=axis,rmse=val,limit=limit,ok=int(val<=limit)))
    csv_out(out/'分段.csv',summary)
    csv_out(out/'分轴.csv',axes)
    for r in summary:
        if r['horizon_ms'] in (20,100,200) and r['source'] in TEST:
            print(r['source'],r['mode'],r['horizon_ms'],*[round(r[k],4) for k in ('leg','wheel','gmax','passes')])

def run(inputs,prior,folder):
    base=prior/'双向拟合/frozen.json'
    fit=load(base)['best']
    out=folder/'短期预测'
    out.mkdir()
    jobs=[(inputs,out,n,j,fit) for n in TRAIN+TEST for j in range(2 if n.startswith('D') else 1)]
    write(out/'design.json',dict(cases=[(j[2],j[3]) for j in jobs],fit=sha(base),code=sha(Path(__file__)),
         plan=sha(PLAN.with_name('short.md')),horizon_ms=200,stride_ms=200))
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(trial,jobs))
    files=[f for _,_,f in results]
    csv_out(out/'轨迹.csv',files)
    csv_out(out/'支持.csv',[r for _,group,_ in results for r in group])
    csv_out(out/'逐窗.csv',[r for group,_,_ in results for r in group])
    report(out,files)

if __name__=='__main__':
    *inputs,prior,folder=map(Path,sys.argv[1:])
    run(tuple(inputs),prior,folder)
