"""Same initialization and recorded commands for every simulated ablation."""
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from multiprocessing import get_context
from pathlib import Path
import sys,os
import numpy as np
import mujoco as mj
from .long_capture import (HERE,OLD,FILES,FRAMES,inputs,prepare,read,sha,need,ref,digest)
from .long_sim import simulate
from .long_feedback import ARMS
from .long_metrics import metric

def trial(job):
    key,frame,mode=job
    w,ids=robot
    stream,info,*_=sources[key]
    config=models[frame]
    old=previous[key,frame]
    d,grid,cmd=prepare(w,ids,config,stream,info,old)
    x,tau,add,contact,extra=simulate(w,ids,d,cmd,mode)
    y=config[2].restore(x)
    h=digest(x,tau)
    if mode=='off':
        need(h==old['trace'] and digest(y)==old['observed'],'baseline hash')
    tag=dict(clip=key,frame=frame,mode=mode,seed_ns=int(grid[0]))
    scores,episodes,seg,out=metric(tag,grid,y,stream,config[1].T@d.qvel[:3],contact)
    full=scores[-1]
    if mode=='off':
        a=next(r for r in read(OLD/'整段.csv') if r['clip']==key and r['arm']==frame)
        c=next(r for r in read(OLD/'失配.csv') if r['clip']==key and r['arm']==frame)
        for k in ('hip','leg8','wheel','gyro','tilt','yaw','yaw_end'):
            need(float(a[k])==full[k],'baseline scores '+k)
        for k in ('contact_ms','first_geom','contact_samples'):
            need(c[k]==str(extra[k]),'baseline contact '+k)
        for k in ('tilt3_ms','tilt10_ms','tilt30_ms'):
            need(c[k]==str(out[k]),'baseline timing '+k)
    for ms in (480,2000):
        i=ms*2
        extra[f'trace_{ms}']=digest(x[:i],tau[:i])
        extra[f'cmd_{ms}']=digest(add[:i])
    timing=dict(**tag,status=info['status'],reason=info['reason'],
        cmd_ns=info['start_ns'],enter_ms=(info['enter_ns']-grid[0])/1.e6,
        release_ms=(info['stop_ns']-grid[0])/1.e6,end_ms=int(full['ms']),
        history=old['history'],tape=old['tape'],trace=h,observed=digest(y),
        correction=digest(add),**out,**extra)
    print(key,frame,mode,'tilt',round(full['tilt'],3),'yaw',round(full['yaw'],3),
          'first_ground',extra['contact_ms'],'early',out['tilt3_ms'],flush=True)
    return timing,scores,episodes,seg

def run(dest,n):
    global robot,models,sources,previous
    need(1<=n<=6 and dest.parent==HERE and not dest.exists() and
         Path(os.environ['TMPDIR']).resolve()==HERE,'scope')
    robot,models,sources,previous,meta=inputs()
    jobs=[(k,f,mode) for f in ('mix','gap120') for mode in ARMS for k in FILES]
    with ProcessPoolExecutor(n,mp_context=get_context('fork')) as pool:
        result=list(pool.map(trial,jobs))
    with TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'output'
        p.mkdir()
        ref.dump(p/'时刻.csv',[e[0] for e in result])
        for j,name in enumerate(('各轴','越线','分时'),1):
            ref.dump(p/(name+'.csv'),[r for e in result for r in e[j]])
        root=Path(__file__).parent
        code=[root/('long_'+name+'.py') for name in ('capture','feedback','math','sim','metrics','run')]
        ref.put(p/'来源.json',dict(**meta,numpy=np.__version__,mujoco=mj.__version__,
            trials=len(jobs),code={f.name:sha(f) for f in [*code,HERE/'plan.md']}))
        p.rename(dest)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
