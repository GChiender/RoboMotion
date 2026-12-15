"""Time-of-branch sensitivity at fixed gains, exact recorded MIT."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import copy,json,sys
import numpy as np
import mujoco as mj
import joint_response as jr
from s2r_clock.edge import table,quality
from . import run as prefix
from .edge_roll import (base,record,phase,policy_clock,old,sha,require,DEV,CHECK,
                         MS,STEP,HERE,held,run)
from .edge_score import get,event,compatible,aligned,detail
REFERENCE=HERE.parent/'main/试验'
SEALS={'开发.json':'7d475ee68d60fe58bec1e7edb0f14888c399e9aaf213b14659a2deb1c2742544',
       '复核.json':'4a03635208bb5021db4d57a0353247a1f2e39e4f6c6b01a638237a5461168599'}
AGES=(50,100,200)


def reference(key,name):
    file=REFERENCE/('开发.json' if key in DEV else '复核.json')
    require(sha(file)==SEALS[file.name] and sha(REFERENCE/name)==json.loads(file.read_text())['sha'][name],
            'changed initialization')
    return get(REFERENCE/name)


def store(out,name,values):
    if (out/name).is_file():
        source=get(out/name)
        require(set(source)==set(values),'recovery keys')
        for k,a in values.items():np.testing.assert_array_equal(source[k],a)
        return
    with (out/name).open('xb') as f:np.savez_compressed(f,**values)


def run_one(task):
    out,key,args,events,arm=task
    phase.WORK=policy_clock.WORK=HERE
    g=args['t']
    ref=reference(key,key+'_'+arm+'.npz')
    actor=phase.independent(args['cmd'],g,old.LAG,args['params'])
    if arm=='full':
        seed=reference(key,key+'_seed.npz')
        seed['names']=tuple(seed['names'])
        seed['walking']=seed['walking'].item()
        prefix.install(actor,seed,'full')
    w=actor.world
    delay=actor.delay[:,0].astype(np.int64)*STEP
    tick=actor.ticks
    trigger=tick[np.flatnonzero(np.diff(actor.walking.astype(int))==1)+1]
    base_t=g[0]+STEP*np.arange(len(g)*40)
    spans={}
    starts={}
    for (turn,tx,u),fire in zip(events,trigger,strict=True):
        at=int(get(out/f'{turn}_real.npz')['at'])
        for age in AGES:
            left=base_t.searchsorted(at-age*MS,'right')-1
            right=base_t.searchsorted(at+62*MS)+1
            require(0<left<right<len(base_t),'support')
            spans[turn,age]=(left,right)
            starts[left]=None
    n=0
    x=np.empty((len(base_t),32))
    advance=mj.mj_step
    def tap(model,d):
        nonlocal n
        if n in starts:starts[n]=copy.copy(d)
        x[n,:16],x[n,16:]=d.qpos[w.qi],d.qvel[w.vi]
        advance(model,d)
        n+=1
    stats=[]
    with patch.object(mj,'mj_step',tap):
        for _ in g:
            stats.append(record(actor))
            actor.step(None)
    u=np.array(actor.targets)
    for k,arr in [('x',stats),('tick',tick),('mit',u)]:np.testing.assert_array_equal(ref[k],arr)
    for (turn,tx,mit),fire in zip(events,trigger,strict=True):
        real=get(out/f'{turn}_real.npz')
        at=int(real['at'])
        left,right=spans[turn,100]
        jt=tick.searchsorted(fire)
        free=dict(t=base_t[left:right],x=x[left:right],tick=tick[jt-14:jt+8],mit=u[jt-14:jt+8],edge=fire)
        if arm=='sr9':
            prev=get(out/f'{turn}_free.npz')
            for k in ('tick','mit','edge'):np.testing.assert_array_equal(prev[k],free[k])
        else:store(out,f'{turn}_full.npz',free)
        for age in AGES:
            left,right=spans[turn,age]
            grid=base_t[left:right]
            tape=held(tx,mit,grid[:-1],delay)
            vals,_=run(w,starts[left],tape)
            if age==100 and arm=='sr9':
                prev=get(out/f'{turn}_tape.npz')
                np.testing.assert_array_equal(vals,prev['x'])
                np.testing.assert_array_equal(grid,prev['t'])
            else:
                store(out,f'{turn}_{arm}_{age}.npz',dict(t=grid,x=vals,edge=at,tick=tx,mit=mit))
        print(turn,arm,'all ages',flush=True)


def score(out,turn):
    real=get(out/f'{turn}_real.npz')
    results=[]
    for arm in ('sr9','full'):
        free=get(out/f'{turn}_{"free" if arm=="sr9" else arm}.npz')
        src=aligned(real,free,'free')
        before=jr.estimate_response(src,event(src))['joints']
        for age in AGES:
            z=get(out/(f'{turn}_tape.npz' if arm=='sr9' and age==100 else f'{turn}_{arm}_{age}.npz'))
            mask=(z['tick']>=real['target_send_ns'][0])&(z['tick']<=real['target_send_ns'][-1])
            np.testing.assert_array_equal(z['tick'][mask],real['target_send_ns'])
            np.testing.assert_array_equal(z['mit'][mask],real['target'])
            sim=dict(joint_names=real['joint_names'],t_ns=z['t'],q=z['x'][:,:16],dq=z['x'][:,16:])
            items=jr.estimate_response(real,event(real),sim)['joints']
            for j,(r,alt) in enumerate(zip(items,before,strict=True)):
                a,b,c=r['real'],r['sim'],alt['real']
                n=r['joint']
                require(n==alt['joint'],'order')
                test=compatible(n,a,b)
                info=detail(src,j,c,turn,arm)
                results.append(dict(turn=turn,joint=n,arm=arm,age=age,
                    from_ns=z['t'][0],observed=a['status'],actual_ms=a['delay_ms'],
                    free=c['status'],free_ms=c['delay_ms'],free_reason=info['reason'],
                    free_previous=info['previous_fields'],free_prior30=info['prior30_changes'],
                    replay=b['status'],replay_ms=b['delay_ms'],**test))
    return results


def main(out):
    for keys in [DEV,CHECK]:
        tasks=[]
        for key,raw,args,_ in base.read(keys):
            ids=[list(raw['joint_names']).index(n) for n in args['names']]
            events=[]
            for turn in base.labels(raw,key):
                at=int(get(out/f'{turn}_real.npz')['at'])
                t=raw['raw_target_send_ns']
                ix=(t>=at-225*MS)&(t<=at+72*MS)
                u=raw['raw_target'][ix][:,ids]
                q=quality(t[ix],u[:,:,6])
                require(not q['board_gaps'] and not q['heartbeat_skips'],'early command continuity')
                events.append((turn,t[ix],u[:,:,:6]))
            tasks.extend((out,key,args,events,arm) for arm in ('sr9','full'))
        with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run_one,tasks))
    rows=[]
    for key in DEV+('D1L','D1R','D2L','D2R'):rows.extend(score(out,key))
    require(len(rows)==768,'missing sensitivity')
    table(out/'起点.csv',rows)


if __name__=='__main__':main(Path(sys.argv[1]))
