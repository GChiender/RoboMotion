"""Replay the very same physical approach in each arm. Never feed back a future observation."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys
from s2r_dispatch.collate import read,csv_out
from .routes import g,brake,ground_stress,sha,require,write,load,TEST
from .measure import settled


def one(job):
    root,rec,rule=job
    site,model,surface,case=map(rec.get,('site','model','surface','case'))
    path=root/surface/'ramp'/f'{site}_{model}_hybrid_{case}'
    source=load(path/'result.json')
    trace=path/source['name']/'trace.npz'
    require(rec['trace']==sha(trace)==source['npz'],'trace')
    i=int(rec['veto_ms'])//20
    split=i+int(rec['zero_ms'])//20
    with np.load(trace) as z:
        ob=z['observations']
        next_move=np.flatnonzero(ob[i:,17])
        end=i+int(next_move[0]) if len(next_move) else len(ob)
        require((ob[i-1,17]==1) and not ob[i:end,17].any() and not z['requested'][i:end].any(),'veto')
        cmd=z['command'][:end]
        require(split>i and abs(cmd[split-1]).max()>1e-10 and not (abs(cmd[split:])>1e-10).any(),'zero')
        before=z['warm']
        traj=z['plant'][:end]
        mit=z['mit'][:end]
    layout=load(root/'地图.json')[site]
    agent=brake.Brake('ramp')
    with ExitStack() as ctx:
        if surface=='SDW':ctx.enter_context(ground_stress.experiment())
        ctx.enter_context(patch.dict(g.sim.gc.EXTRA,g.SURF))
        for obj,k,v in [(g.hold_plant,'mu',g.mu),(g.grade,'mu',g.mu),(g.hold_plant,'Hold',g.d.ramp.Ramp)]:
            ctx.enter_context(patch.object(obj,k,v))
        w,p=g.sim.setup(layout,surface,model)
        g.physical(w,p,surface,model)
        orig=w.actor.step
        def control(o,down,q,v,c):
            raw=orig(o,down,q,v,c)
            if t< -80:return raw
            return agent.apply(c,q[-4:],v[-4:],raw)
        w.actor.step=control
        actual=g.mj.mj_step
        states=np.empty(((end-i)*40,8))
        count=0
        def sample(m,d):
            nonlocal count
            actual(m,d)
            if t>=i:
                states[count,:2]=d.qpos[:2]
                states[count,2:]=d.qvel[:6]
                count+=1
        ctx.enter_context(patch.object(g.mj,'mj_step',sample))
        q,dq=w.data.qpos,w.data.qvel
        for t in range(-160,end):
            if t==split:
                require(agent.anchor is None,'previous released')
                agent=brake.Brake(rule)
            y,hit=p.step(w,np.zeros(3) if t<0 else cmd[t].copy())
            require(not hit,'physics')
            if t<0:np.testing.assert_array_equal(np.r_[q[:7],dq[:6]],before[t])
            elif t<split or rule=='ramp':
                np.testing.assert_array_equal(y,mit[t])
                np.testing.assert_array_equal(np.r_[q[:7],dq[:6],q[w.qi],dq[w.vi]],traj[t])
    require(count==len(states),'sampling')
    mag=np.linalg.norm(states[:,:2]-traj[i-1,:2],axis=1)*1000
    v=np.hypot(*states[:,2:4].T)
    spin=np.linalg.norm(states[:,5:8],axis=1)
    still=settled(v.reshape(-1,40).max(1),spin.reshape(-1,40).max(1))
    ix=np.flatnonzero(still)
    require(len(ix)>0,'settle')
    a=int(ix[0])
    peak=np.asarray(p.effort)[160+split:]
    if rule=='ramp':
        require((a+1)*20==int(rec['settled_ms']) and
           abs(mag[39::40].max()-float(rec['stop_mm']))<1e-9,'reference')
    file=root/'同状态'/f'{site}_{surface}_{model}_{case}_{rule}.npz'
    with file.open('xb') as f:np.savez_compressed(f,initial=traj[i-1],elapsed=states,torque=peak)
    return dict(site=site,surface=surface,model=model,case=case,rule=rule,veto_ms=i*20,zero_ms=(split-i)*20,
         entry_mm_s=rec['entry_mm_s'],until_ms=end*20,stable_ms=(a+1)*20,peak_mm=mag.max(),
         rebound=int(not still[a:].all()),final_ok=int(still[-1]),peak_nm=peak[:,0].max(),
         after_mm=np.linalg.norm(states[(a+1)*40-1:,:2]-states[(a+1)*40-1,:2],axis=1).max()*1000,
         over=int(peak[:,2].sum()),trace=rec['trace'],data_sha=sha(file))


def main(root):
    g.d.offline()
    folder=root/'同状态'
    folder.mkdir()
    rows=[r for r in read(root/'任务.csv') if r['rule']=='ramp']
    write(folder/'冻结.json',dict(cases=len(rows),source=sha(root/'任务.csv'),code=sha(Path(__file__)),
         design=sha(TEST/'split.md'),modes=brake.MODES))
    with ProcessPoolExecutor(10) as pool:data=list(pool.map(one,[(root,r,b) for r in rows for b in brake.MODES]))
    csv_out(folder/'停车.csv',data)
    print(len(data),'exact common prefixes and original ramp matches')


if __name__=='__main__':main(Path(sys.argv[1]))
