"""Rebuild the last moving instant from the archived closed-loop inputs."""
import numpy as np
from s2r_mapshift.source import HERE as OLD,load,read,require,sha,put
HERE=OLD.parents[1]/'task_p30w_s2r_rebound/main'
PIN='a8e0a48c58de875e0810fa21edb02cf106000a587f550dd11e774fc0f00c0b75'
def locate(c,request):
    i=(request+3200)//20
    if not (0<i<len(c) and c[i,0]==request and np.all(np.diff(c[:,0])==20)
            and np.isfinite(c).all() and c[i-1,2:5].any()):raise ValueError('bad clock or command')
    zeros=np.where((c[i:,2:5]==0.).all(axis=1))[0]
    if not len(zeros):raise ValueError('incomplete ramp')
    return int(zeros[0]+i)

from concurrent.futures import ProcessPoolExecutor,as_completed
import sys, time,json
def jobs():
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent mismatch')
    maps=load()
    traces={(r['site'],r['mode']):r['trace'] for r in read(OLD/'评估/工单.csv')}
    return [(r,traces[r['site'],r['mode']],maps[r['site']][1]) for r in read(OLD/'评估/制动.csv')]
def key(row):return row['site']+'_'+row['mode']
def parent(job):
    r,h,_=job
    path=OLD/'实跑'/key(r)/'trace.npz'
    require(sha(path)==h,'trace')
    with np.load(path,allow_pickle=False) as f:
        c,s,m=f['control'],f['state'],f['mit']
    z=locate(c,int(r['request']))
    require(int(c[z,0])==int(r['request'])+int(r['zero_ms']) and not c[z:z+120,2:5].any(),'window')
    return c,s,m,z
def setup(job):
    from s2r_jointloop.mission import setup
    r,_,scene=job
    return setup(dict(scene,id=r['site']),'flat','fit1')
def state(w):
    from s2r_jointloop.mission import gc
    d=w.data
    return np.concatenate((d.qpos[:7],d.qvel[:6],d.qpos[w.qi],d.qvel[w.vi],[gc.heading(d.qpos)]))
def capture(job):
    r,h,_=job
    c,s,m,z=parent(job)
    w,p=setup(job)
    import mujoco as mj
    require(np.array_equal(s[0],state(w)),'initial')
    mode=mj.mjtState.mjSTATE_INTEGRATION
    size=mj.mj_stateSize(w.model,mode)
    all_states=np.empty((z+1,46));all_states[0]=s[0]
    commands=[]
    for i in range(z):
        u,hit=p.step(w,c[i,2:5])
        require(not hit,'contact')
        all_states[i+1]=state(w)
        commands.append(u)
    require(np.array_equal(all_states,s[:z+1]) and np.array_equal(commands,m[:z]),'nonidentical prefix')
    checkpoint=np.empty(size)
    mj.mj_getState(w.model,w.data,checkpoint,mode)
    require(w.actor.driver.mode is True,'no walking history')
    a,b,f,g=w.aged
    dest=HERE/'初态'/(key(r)+'.npz')
    with dest.open('xb') as fd:
        np.savez_compressed(fd,checkpoint=checkpoint,omega=a,down=b,q=f,dq=g,previous=w.previous,z=z)
    return dict(name=key(r),zero_ms=int(c[z,0]),steps=z,trace=h,initial=sha(dest))
def run(n):
    import time
    t=time.time()
    items=jobs()
    dest=HERE/'初态'
    dest.mkdir(exist_ok=True)
    result={}
    with ProcessPoolExecutor(n) as pool:
        todo={pool.submit(capture,j):j for j in items if not (dest/(key(j[0])+'.npz')).exists()}
        for f in as_completed(todo):
            entry=f.result()
            put(dest/(entry['name']+'.json'),entry)
            print(len(todo),round(time.time()-t,1),entry['name'],entry['steps'],flush=True)
    for r,h,_ in items:
        row=json.loads((dest/(key(r)+'.json')).read_text())
        require(row['trace']==h and row['initial']==sha(dest/(key(r)+'.npz')),'resume mismatch')
        result[key(r)]=row
    put(HERE/'起点.json',result)
    print('exact prefix',len(result),sum(r['steps'] for r in result.values()))
if __name__=='__main__':run(int(sys.argv[1]))
