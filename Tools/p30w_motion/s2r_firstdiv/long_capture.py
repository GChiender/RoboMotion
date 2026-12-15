"""Load only the pinned four turn recordings and later analysis prerequisites."""
from pathlib import Path
import json
import numpy as np
from s2r_floorframe.turn_run import (MS,STEP,need,ROOT,FILES,read,sha,frozen,prior,capture,
                                  world,seed,src,digest,arm_tape,ref)
HERE=ROOT/'unit_tests/task_p30w_s2r_firstdiv/long'
PREV=ROOT/'unit_tests/task_p30w_s2r_floorframe'
OLD=PREV/'turn/正式'
TURN='58cecab328e1c8279f05443a652fddc6c373eefd29bf95387794ade5a81116fb'
SEAL='a04f4c579b18cf58e6937fc67e5ca199bb36f18c95cbd72f6136e80c7f9605f4'
FRAMES=('gap120','mix')

def inputs():
    need(sha(PREV/'SHA256SUMS')==SEAL and sha(OLD.parent/'SHA256SUMS')==TURN,'layer 73 pin')
    manifest={n:h for h,n in (r.split('  ',1) for r in (PREV/'SHA256SUMS').read_text().splitlines())}
    dependencies={}
    source=ROOT/'Tools/p30w_motion/s2r_floorframe'
    for p in [*source.glob('turn_*.py'),source/'frame.py',*OLD.iterdir()]:
        label=str(p.relative_to(ROOT))
        need(sha(p)==manifest[label],'frozen artifact '+label)
        dependencies[label]=manifest[label]
    lineage=frozen()
    meta=json.loads((OLD/'来源.json').read_text())
    need(meta['inputs']==lineage and sha(src.URDF)==meta['urdf']==src.SHA,'ancestry')
    models,fit=prior()
    need(fit==meta['calibration'],'frame history')
    latest=max(fit['cuts'].values())
    sources={k:capture(k,latest) for k in FILES}
    files={}
    for k,(stream,tag,clocks,grid,ids) in sources.items():
        archived=next(r for r in read(OLD/'原始标签.csv') if r['clip']==k)
        need(all(archived[key]==str(tag[key]) for key in tag),'trial labels')
        files.update(ids)
    need(all(meta['files'][p]==h for p,h in files.items()),'stream identity')
    logs={(r['clip'],r['arm']):r for r in read(OLD/'轨迹.csv')
          if r['shift']=='-2' and r['arm'] in FRAMES}
    need(len(logs)==8,'73 coverage')
    return world(),models,sources,logs,dict(layer73=SEAL,turn73=TURN,dependencies=dependencies,
        source=files,urdf=src.SHA,device=src.DEVICE,training_cuts=fit['cuts'])

def prepare(w,ids,config,stream,info,row):
    jt,j,it,imu,tx,u=stream
    i=int(it.searchsorted(info['start_ns']))
    b=int(it[i])
    end=int(row['span_ms'])
    need(b==int(row['seed_ns']) and b+end*MS>=info['stop_ns']+480*MS,'seed')
    grid=b+np.arange(2*end)*STEP
    prefix=slice(jt.searchsorted(it[i-24],'right')-1,jt.searchsorted(b,'right'))
    hist=slice(i-24,i+1)
    need(len(jt[prefix])>0 and jt[prefix][-1]<=b and it[hist][-1]==b,'causal')
    d,h,gap=seed(w,ids,config,it[hist],imu[hist],jt[prefix],j[prefix])
    tape=arm_tape('record',b,grid,tx,u,None,None)
    need(h==row['history'] and digest(grid,tape)==row['tape']==row['command'],'seed and command')
    return d,grid,tape
