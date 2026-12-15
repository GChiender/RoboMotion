"""Replay fixed SR9 and fork short MIT windows at the eight walk onsets."""
from pathlib import Path
import sys,copy,csv
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r_coasting.change_roll import (base,archived,row,record,phase,policy_clock,old,
                                      sha,require,DEV,CHECK,MS,STEP)
from s2r_clock.edge import quality,TARGET
from .edge_probe import held,freeze

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_prefix/edge'
LEGACY=base.D/'原厂策略闭环/边沿时标01/起转128.csv'
PIN='f663cdd0fc6f27fcbf231abfa0b6943802e47764692d1707aa8141b487653e2d'


def legacy():
    require(sha(LEGACY)==PIN,'onset change')
    with LEGACY.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    require(len(rows)==128 and len({(r['turn'],r['joint']) for r in rows})==128,'onset keys')
    return {(r['turn'],r['joint']):r for r in rows}


def window(raw,key,start,names):
    path=base.D/'备份/全场母源.npz' if key in CHECK else base.INPUT/(base.FILES[key]+'.npz')
    jt,tm=raw['send_ns'],raw['raw_target_send_ns']
    ids=[list(raw['joint_names']).index(n) for n in names]
    test=lambda t:(t>=start-140*MS)&(t<=start+72*MS)
    f,g=test(jt),test(tm)
    with np.load(path) as d:
        require(list(d['target_fields'])==TARGET and sha(path)==base.PINS[path],'raw MIT')
        extra=dict(mono_ns=d['mono_ns'][f],target_mono_ns=d['raw_target_mono_ns'][g],
                   err_num=d['err_num'][f][:,ids],state_num=d['state_num'][f][:,ids])
    t=tm[g];u=raw['raw_target'][g][:,ids]
    idx=t.searchsorted(start)
    q=quality(t,u[:,:,6])
    require(not q['board_gaps'] and not q['heartbeat_skips'] and max(np.diff(jt[f]))<=4*MS and
            np.all(extra['err_num']==0) and np.all(extra['state_num']==4096) and
            t[idx]==start and np.all(u[idx-1,12:,4]==5) and np.all(u[idx,12:,4]==3),'real coverage')
    return dict(joint_names=names,send_ns=jt[f],target_send_ns=t,target=u[:,:,:6],target_fields=TARGET[:6],
                q=raw['q'][f][:,ids],dq=raw['dq'][f][:,ids],heart=u[:,:,6],at=start,**extra)


def run(w,state,tape):
    d=copy.copy(state)
    x=np.empty((len(tape)+1,32))
    for i,cmd in enumerate(tape):
        x[i,:16],x[i,16:]=d.qpos[w.qi],d.qvel[w.vi]
        p,v,ff,kp,kd,eff=cmd.T
        tau=ff+kp*(p-d.qpos[w.qi])+kd*(v-d.qvel[w.vi])
        cap=np.minimum(eff,w.limit)
        d.ctrl[w.ai]=np.clip(tau,-cap,cap)
        mj.mj_step(w.model,d)
    x[-1,:16],x[-1,16:]=d.qpos[w.qi],d.qvel[w.vi]
    require(np.isfinite(x).all() and not any(a.number for a in d.warning),'branch dynamics')
    return x,d


def fork(w,delay,start,t,tx,mit,at):
    require(t[0]<=at-100*MS and t[0]>at-101*MS and t[-1]>=at+62*MS,'roll range')
    j=tx.searchsorted(at)
    require(tx[j]==at,'mode')
    block=held(tx,mit,t[:-1],delay)
    b=t.searchsorted(at)
    before,middle=run(w,start,block[:b])
    after,_=run(w,middle,block[b:])
    np.testing.assert_array_equal(before[-1],after[0])
    whole=np.concatenate([before[:-1],after],axis=0)
    stop=t.searchsorted(at+21*MS,'right')
    chunk=t[b:stop-1]
    def counter(mode,id):
        changed=freeze(mit,j,mode,id)
        controls=held(tx,changed,chunk,delay)
        return run(w,middle,controls)[0]
    fixed=counter('fixed',0)
    without=np.stack([counter('without',j) for j in range(16)])
    isolated=np.stack([counter('isolated',j) for j in range(16)])
    arms=np.stack((whole[b:stop],fixed,*without,*isolated))
    np.testing.assert_array_equal(arms[:,0],np.broadcast_to(after[0],arms[:,0].shape))
    return dict(t=t,x=whole,variant_t=t[b:stop],variants=arms,edge=at,tick=tx,mit=mit,delay=delay)


def record_one(job):
    out,key,args,events=job
    phase.WORK=policy_clock.WORK=HERE
    g=args['t']
    ref=archived(key+'_0_0.npz')
    runner=phase.independent(args['cmd'],g,old.LAG,args['params'])
    w=runner.world
    tick=runner.ticks
    delay=runner.delay[:,0].astype(np.int64)*STEP
    np.testing.assert_array_equal(tick,ref['tick'])
    np.testing.assert_array_equal(delay,np.r_[[4*MS]*4,[0]*12])
    starts=np.flatnonzero(~runner.walking[:-1]&runner.walking[1:])+1
    require(len(starts)==len(events),'count')
    n=0
    base_t=g[0]+STEP*np.arange(len(g)*40)
    watch=np.zeros(len(base_t),bool)
    spans={}
    cuts=set()
    snapshots={}
    trace={}
    for (name,real),j in zip(events,starts,strict=True):
        for label,at in [('free',tick[j]),('tape',real['at'])]:
            i=base_t.searchsorted(at-100*MS,'right')-1
            end=base_t.searchsorted(at+62*MS)+1
            require(0<i<end<len(base_t),'window')
            watch[i:end]=True
            spans[name,label]=(i,end,j)
            cuts.add(i)
    advance=mj.mj_step
    def tap(m,d):
        nonlocal n
        if watch[n]:
            if n in cuts:snapshots[n]=copy.copy(d)
            trace[n]=row(w,d)[10:]
        advance(m,d)
        n+=1
    with patch.object(mj,'mj_step',tap):
        x=[]
        for _ in g:
            x.append(record(runner))
            runner.step(None)
    require(n==len(base_t),'clock')
    np.testing.assert_array_equal(ref['x'],x)
    u=np.asarray(runner.targets)
    np.testing.assert_array_equal(ref['mit'],u)
    for name,real in events:
        def save(label,z):
            with (out/f'{name}_{label}.npz').open('xb') as f:np.savez_compressed(f,**z)
        save('real',real)
        for label in ['free','tape']:
            i,end,j=spans[name,label]
            if label=='free':
                sl=slice(j-14,j+8)
                tx,mit,at=tick[sl],u[sl],tick[j]
            else:
                tx,mit,at=real['target_send_ns'],real['target'],real['at']
            z=fork(w,delay,snapshots[i],base_t[i:end],tx,mit,at)
            if label=='free':np.testing.assert_array_equal(z['x'],np.array([trace[k] for k in range(i,end)]))
            save(label,z)
        print(name,'archived baseline exact, 2 x 34 branches',flush=True)


def main(out):
    out.mkdir()
    prior=legacy()
    for keys in [DEV,CHECK]:
        tasks=[]
        for key,raw,args,_ in base.read(keys):
            names=args['names']
            events=[]
            for name in base.labels(raw,key):
                at,={int(prior[name,n]['mit_ns']) for n in names}
                events.append((name,window(raw,key,at,names)))
            tasks.append((out,key,args,events))
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(record_one,tasks))


if __name__=='__main__':main(Path(sys.argv[1]))
