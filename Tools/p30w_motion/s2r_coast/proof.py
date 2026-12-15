"""Independent tick-level evidence for baseline and limited yaw hold. No hardware."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import numpy as np
from s2r_arrival import pulse,drift_score
from s2r_sweep.verdict import read,load,save,require,sha
from s2r_sweep.study import OLD as prev
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coast/main'
OLD=prev.parent/'起点与转向01'
PIN='19e528d36f817384cee5c127f99d5f30a41761675b7e42fb69d3d1112daad548'
PLANS={'standard':'原带','buffer':'宽带'}

def inputs():
    require(sha(OLD/'SHA256SUMS')==PIN,'manifest')
    manifest={name:h for h,name in (l.split('  ',1) for l in (OLD/'SHA256SUMS').read_text().splitlines())}
    rows=[]
    for p,name in PLANS.items():
        key=name+'核验/任务.csv'
        require(sha(OLD/key)==manifest[key],'roster')
        for r in read(OLD/key):
            f=OLD/r['source']
            require(p==r['plan'] and r['trace']==manifest[r['source']],'layout')
            for path in [f.parent/'review.json',f.parent.parent/'hold.npz',f.parent.parent/'monitor.npz']:
                require(sha(path)==manifest[path.relative_to(OLD).as_posix()],'source')
            rows.append(r)
    require(len(rows)==len({(r['plan'],r['site'],r['kind']) for r in rows})==256,'scope')
    return rows

def clock_check(clock,obs,cap,cmd):
    n=len(cap)
    if (clock.shape[0]!=n or len(obs)!=n or len(cmd)!=n or not np.all(np.isfinite(clock)) or
        not np.all(np.isfinite(obs)) or not np.all(np.isfinite(cmd)) or
        not np.array_equal(clock[:,0],obs[:,0]) or not np.array_equal(clock[:,0],20*np.arange(n))):
        raise ValueError('clock gap')
    zero=abs(cmd).max(axis=1)<=1.e-10
    flagged=zero&(abs(clock[:,1:5]).max(axis=1)>=12.49)
    t=np.arange(n)
    expected=np.maximum.accumulate(np.where(flagged,t,-1))>np.maximum.accumulate(np.where(~zero,t,-1))
    if not np.array_equal(cap,expected):raise ValueError('clipped clock')

def check(f,updated):
    tasks=load(f.with_name('review.json'))['tasks']
    with np.load(f) as z,np.load(f.parent.parent/'monitor.npz') as mon,np.load(f.parent.parent/'hold.npz') as held:
        obs=z['observations'];cmd=z['command'];mit=z['mit'][:,-4:]
        cap=mon['anchors'][80:,1].astype(bool);clock=held['clock'][160:]
    clock_check(clock,obs,cap,cmd)
    require(not mit[cap,:,:2].any() and not mit[cap,:,3].any() and np.all(np.isfinite(mit)),'MIT')
    stops=np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2)
    changes=[]
    for i,j in stops:
        _,goal,h,_=tasks[int(obs[i,1])]
        xy=np.array(goal)
        v=clock[i:j,5:9]
        ob=obs[i:j]
        lagged=ob.copy()
        lagged[:,2:4]=ob[np.maximum(0,np.arange(len(ob))-5),2:4]
        base=drift_score.common('common',v,lagged,xy,h)
        timed=pulse.reconstruct(v,ob,xy,h)
        np.testing.assert_allclose(mit[i:j,:,2],timed if updated else base,rtol=0,atol=1.e-10)
        require(abs(timed).max()<=1.20000001 and abs(np.diff(timed,axis=0)).max(initial=0.)<.1200001,'limits')
        hit=pulse.start(ob[:,4],h)
        if hit is None:
            require(np.array_equal(timed,base),'no trigger')
            continue
        delta=np.max(abs(timed-base),axis=1)
        points=np.flatnonzero(delta>1.e-10)
        changes.append(dict(first=int(i+hit),step=int(ob[0,1])+1,active_ticks=len(points),
            actuated=int(i+points[0]) if len(points) else -1,peak_nm=float(abs(timed).max()),
            last=int(i+points[-1]) if len(points) else -1,clipped_end=int(j),
            blocked=int(obs[i+hit,7]),duration=int(len(ob)-hit)))
    return dict(ticks=len(obs),segments=len(stops),clipped=int(cap.sum()),triggers=len(changes),
          trigger=changes[0]['first'] if changes else -1,step=changes[0]['step'] if changes else -1,
          first=next((c['actuated'] for c in changes if c['actuated']>=0),-1)),changes

def screen(r):
    f=OLD/r['source']
    require(sha(f)==r['trace'],'trace')
    summary,events=check(f,False)
    key={k:r[k] for k in ['plan','site','kind','trace']}
    return dict(**key,**summary),[dict(**key,**e) for e in events]

def run(dest,n):
    rows=inputs()
    with ProcessPoolExecutor(n) as pool:summary,events=zip(*pool.map(screen,rows))
    dest.mkdir()
    save(dest,'筛查',summary)
    save(dest,'反事实',sum(events,[]))
    print('hypothetical only',Counter((r['plan'],r['trigger']!=-1) for r in summary),sum(len(x) for x in events))

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
