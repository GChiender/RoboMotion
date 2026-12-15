"""A one-step policy trained from controlled, fully simulated brake branches."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_mission.branch import g,sim,m,read,csv_out
from s2r_frontier import age
from s2r_rgb.inputs import require,sha,write
from s2r_visibility import rooms
from . import policy
ROOT=rooms.O/'视觉/交付余量01'
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_reserve/main'
def train_job(job):
    row,scene,coef,out=job
    s=row['site']
    src=ROOT/'双组'/row['source']
    require(sha(src)==row['trace'],'trajectory')
    with np.load(src) as z:
        command,source,history,ob,warm=(z[k] for k in ("command","plant","mit","observations","warm"))
    k=int(row['deny_ms'])//20
    require(ob[k,7] and not ob[:k,7].any() and not ob[k:k+100,17].any(),'veto')
    goals=json.loads(src.with_name('review.json').read_text())['tasks']
    poses=[];peaks=[];record=[];orders=[];actions=[]
    original=g.mj.mj_step
    def measure(model,data):
        original(model,data)
        if j>=k:peaks.append((np.linalg.norm(data.qvel[:2]),np.linalg.norm(data.qvel[3:6])))
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'),patch.object(g.mj,'mj_step',measure):
        w,p=sim.setup(scene,'DW','sr9')
        controller=w.actor.step
        keeper=age.delayed(100,True)('ramp')
        def tick(omega,down,q,v,cmd):
            mit=controller(omega,down,q,v,cmd)
            if j<-80:return mit
            if j<0:return m.watch.Bounded.apply(keeper,cmd,q[-4:],v[-4:],mit)
            x,y,h,_=sim.packet(w)
            _,goal,head,_=goals[int(ob[j,1])]
            keeper.observe(x,y,sim.gc.heading(sim.instant(x,y,h)),goal,head)
            raw=keeper.apply(cmd,q[-4:],v[-4:],mit)
            if j<k:return raw
            actions.append([*v[-4:],*raw[-4:,1]])
            return policy.brake(raw,v[-4:],cmd,True,coef)
        w.actor.step=tick
        u=np.zeros(3)
        for j in range(-160,k+100):
            if 0<=j<k:u=command[j].copy()
            if j>=k:
                if j==k:
                    state=policy.state(w.aged[3][-4:],u)
                    anchor=w.data.qpos[:2].copy()
                u+=np.clip(-u,[-.02,-.02,-.04],[.02,.02,.04])
                require(np.array_equal(u,command[j]),'original slew')
            mit,hit=p.step(w,u)
            truth=np.r_[w.data.qpos[:7],w.data.qvel[:6],w.data.qpos[w.qi],w.data.qvel[w.vi]]
            require(not hit and not hasattr(p,'issue'),'physics')
            if j<0:require(np.array_equal(truth[:13],warm[j+160]),'warm '+str((j,max(abs(truth[:13]-warm[j+160])))))
            elif j<k or not coef:
                require(np.array_equal(truth,source[j]) and np.array_equal(mit,history[j]),'baseline '+str((s,j)))
            if j>=k:poses.append(truth);orders.append(mit)
    x=np.array(poses)
    vel=np.asarray(peaks).reshape(100,40,2).max(axis=1)
    stable=np.flatnonzero(np.lib.stride_tricks.sliding_window_view((vel[:,0]<=.01)&(vel[:,1]<=.05),25).all(1))
    stopped=int(stable[0]+25)*20 if len(stable) else 2000
    torque=np.asarray(p.effort[-100:])
    peak=float(torque[:,0].max())
    tilt=float(np.degrees(np.arccos(np.clip(1-2*(x[:,4]**2+x[:,5]**2),-1,1))).max())
    mm=float(np.linalg.norm(x[:,:2]-anchor,axis=1).max()*1000)
    penalty=1000*int(peak>60 or not len(stable))
    cost=mm+.015*stopped+2*tilt+penalty
    file=out/f'{s}_{int(coef*100)}.npz'
    with file.open('xb') as fd:np.savez_compressed(fd,plant=x,mit=orders,peaks=vel,torque=torque,observations=actions)
    return dict(site=s,coef=coef,mean_wheel=state[0],turn=state[1],mm=mm,tilt=tilt,peak=peak,stable_ms=stopped,
        penalized=penalty,cost=cost,k=k,source=row['trace'],sha=sha(file))
def train(out,n):
    g.d.offline()
    series=read(ROOT/'核验/任务.csv')
    train=[r for r in series if r['arm']=='base' and int(r['site'][1:])<=316]
    maps=json.loads((ROOT/'地图/地图.json').read_text())
    require(len(train)==16 and sha(ROOT/'SHA256SUMS')=='ea28e1a4b87cc469aefa0a0a4e59c43c72aa0e80bb757010736ae882a6702764','inputs')
    out.mkdir()
    write(out/'设计.json',dict(sha={p.name:sha(p) for p in (HERE/'plan.md',Path(__file__),Path(policy.__file__),ROOT/'核验/任务.csv')},
        actions=policy.ACTIONS,sites=[r['site'] for r in train]))
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(train_job,[(r,maps[r['site']],a,out) for r in train for a in policy.ACTIONS]))
    csv_out(out/'训练.csv',rows)
    x=np.array([[r['mean_wheel'],r['turn']] for r in rows]).reshape(16,5,2)
    require((x==x[:,0:1]).all(),'states')
    loss=np.array([r['cost'] for r in rows]).reshape(16,5)
    rule=policy.fit(x[:,0],loss)
    model=dict(rule=rule,mean_cost=loss.mean(0).tolist(),sha=sha(out/'训练.csv'),design=sha(out/'设计.json'))
    write(out/'模型.json',model)
    print(model,sha(out/'模型.json'))
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]))
