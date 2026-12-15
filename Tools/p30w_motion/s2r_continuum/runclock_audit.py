"""Rejudge continuous executions. Rebuild each thermal-start image and every local serial."""
from pathlib import Path
from unittest.mock import patch
import inspect
import numpy as np
from PIL import Image
from s2r_headstart import grade
from s2r_camloop import audit as camera
from s2r_unified import check,run,resume
from s2r_isolation import audit as isolate
from .runclock import WARM_MS,MS,STEP
from .runclock_external import parse
from .runclock_scene import stage,TAG,require,sha

def exposure_slice(rows,cut):
    """Independent transformation by rounded arrival tick, preserving all in-flight work."""
    t0=(cut+WARM_MS)*MS
    current=np.asarray([r for r in rows if r[1]-r[-1]>=cut*MS],dtype=np.int64)
    require(len(current)>6,'clock too short')
    current[:,1:5]-=t0
    split=int(np.searchsorted(current[:,2],-STEP,side='right'))
    require(split>=6 and split<len(current),'no active segment')
    current[:,0]=np.arange(len(current))+7-split
    return current[:split],current[split:]

def first_expiry(table):
    table=np.asarray(table)
    # Include the observed deadline of the last exposure if no replacement ever arrives.
    prev=-(104*MS+2188)
    # Ignore synthetic preheat for a later leg. Its actual preheat is in table.
    if table[0,0]!=7:prev=table[0,1]-table[0,5]
    for n,f,r,q,end,err in table:
        end_tick=((end+STEP-1)//STEP)*STEP
        if end_tick-prev>250*MS:return int((prev+250*MS)//STEP)*20
        prev=f-err
    return int((prev+250*MS)//STEP)*20

def warm_proof(folder,site,table):
    p=folder/'warm.npz'
    with np.load(p) as z:cap=z['capture'];log=z['log'];rgb=z['rgb']
    with np.load(next(folder.rglob('trace.npz'))) as z:warm=z['warm'][:,:7]
    with np.load(next(folder.rglob('async.npz'))) as z:obs=z['updates'][30:];carry=z['capture'][:6]
    require(len(warm)==160 and len(cap)==len(table) and len(rgb)==2*len(table),'preheat length')
    require(np.array_equal(cap[:,0],np.arange(len(cap))) and np.array_equal(cap[:,2:7],table[:,1:])
          and np.array_equal(cap[:,1],((table[:,2]+STEP-1)//STEP)*20),'preheat exposure')
    require(np.array_equal(carry[:,:1],np.arange(6).reshape(6,1)) and
        np.array_equal(carry[:,1:6],cap[-6:,[1,2,5,7,8]]) and carry[:,6].all(),'handoff')
    doc=camera.load(next(folder.rglob('设计.json')))
    room=camera.Room(doc['cases'][doc['jobs'][0][0]]['cfg']['maps'][site])
    for i,item in enumerate(cap):
        for c,stamp in enumerate(item[2:4]):
            pose=camera.interp(warm,int(stamp)+(WARM_MS-20)*MS)
            img=room.frame(pose,c,None)
            require(np.array_equal(img,rgb[i*2+c]),'warm pixels')
            im=Image.fromarray(img)
            require(camera.driver.classify(im,camera.driver.sight.interpret(im))==item[7+c],'warm classifier')
    require(np.array_equal(log[:,0],np.arange(-3180,0,20)),'init tick')
    idx=np.searchsorted(cap[:,5],log[:,0]*MS,side='right')-1
    age=np.where(idx<0,-1,log[:,0]*MS-cap[idx,2]+cap[idx,6])
    require(np.array_equal(log[:,1],idx) and np.array_equal(log[:,2],age) and
        np.array_equal(log[:,3],np.diff(idx,prepend=-1)) and np.all(age<=230*MS),'warm delivery')
    require(int(obs[0,1])==np.searchsorted(carry[:,3],0,side='right')-1 and 0<=obs[0,1]<=5,'stale opening')

def adjust_first_age(warm):
    """Adapt legacy camera verifier's single hardcoded warm stamp to six measured ones.
    Count exposures from the active period only. All indexing still checked against raw arrivals."""
    original=inspect.getsource(camera.camera)
    for was,now in [
        ('arrived=delivery(pairs[:,4],times,obs[:,1]-6,times[-1])',
         '''require(np.array_equal(obs[:,1],np.searchsorted(cap[:,3],times*MS,side='right')-1),'full ordinal')
    arrived=delivery(pairs[:,4],times,np.maximum(-1,obs[:,1]-6),times[-1])'''),
        ('stamps=np.r_[-104*MS-2188,pairs[:,1]-pairs[:,5]]',
         'stamps=np.r_['+repr((warm[-6:,1]-warm[-6:,5]).tolist())+',pairs[:,1]-pairs[:,5]]'),
        ('stamps[idx-5]','stamps[idx]')]:
        require(original.count(was)==1,'audit version')
        original=original.replace(was,now)
    functions={}
    exec(compile(original,'<audit warm handoff>','exec'),vars(camera),functions)
    return functions['camera']

def audit(folder,site,cut,src):
    rows=parse(src)
    base,expiry=grade.reconstruct('ahead')
    require(np.array_equal(np.asarray(rows)[:,[0,1,2,3,5]],base[:,[0,1,2,3,5]]),'unknown clock')
    if cut is None:table=np.asarray(rows);expected=first_expiry(table)
    else:
        warm,table=exposure_slice(rows,cut)
        expected=first_expiry(np.vstack([warm,table]))
    with stage(site,cut,folder,True,src),resume.settings(),patch.multiple(
        isolate,registration=run.registration,monitor=grade.early),patch.multiple(
        check,setup=grade.resume_check.setup,periods=grade.long_check.lagged,profile=lambda _:table,
        wait_proof=grade.grade.audit_wait):
        if cut is None:result=isolate.score(folder,site,TAG,expected)
        else:
            warm_proof(folder,site,warm)
            with patch.object(camera,'camera',adjust_first_age(warm)):
                result=isolate.score(folder,site,TAG,expected)
    row,cross,visits=result
    ref=next(x for x in grade.rows(grade.clock.PREVIOUS/'评估area/执行.csv') if x['site']==site)
    require(ref['shape_sha256']==row['shape_sha256'] and ref['route_sha']==row['route_sha'],'site binding')
    row.update(arm='continuous',scale=2,prior=ref['trace'],measured=row['checked'],extrapolated=0,
        synthetic_stall=0,expected_ms=expected)
    return result
