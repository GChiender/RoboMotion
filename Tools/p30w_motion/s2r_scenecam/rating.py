"""Use delivered camera pairs, not the generation order, to evaluate visual stops."""
import numpy as np
def first(mask):
    ii=np.flatnonzero(mask)
    return int(ii[0]) if len(ii) else None

def stop_index(ticks,active,delivery):
    k=first(ticks>=delivery)
    if k is None:return None
    # First complete 200 ms interval of 10 consecutive 20 ms quiet bins.
    if len(active)-k<10:return None
    ix=first(np.convolve(active[k:].astype(int),np.ones(10,dtype=int),'valid')==0)
    return None if ix is None else k+ix

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,math
from s2r_earlystop import grade as old,newworld
from s2r_impact import spacing
from s2r_jointpatrol import audit,frame_audit as frames
from . import run,scene,world,board
from .run import sha,require,load,write

def foreground(c,event,stamp,start):
    if event:return world.marker(event,stamp)
    if not c['target'] or stamp<start:return None
    l=newworld.lateral(c['side'],stamp-c['reference'],True,False)
    if l is None:return None
    x,y,h=c['anchor'];f=c['distance']
    return x+f*math.cos(h)-l*math.sin(h),y+f*math.sin(h)+l*math.cos(h)

def check_frames(f,q,c,event,room,start):
    with np.load(f) as z:
        rgb=z['rgb'];flags=z['clock'][:,3].reshape(-1,2)
    for a,stored in enumerate(rgb):
        j,cam=divmod(a,2)
        stamp=100*j-cam*4
        pose=world.pose_at(q[j*5],q[1+j*5],cam)
        expected=room.frame(pose,cam,foreground(c,event,stamp,start))
        if not np.array_equal(stored,expected):raise ValueError(f'{f.name} {stamp} {cam} pixels')
    change=board.delta(rgb,200)
    return dict(exact_frames=len(rgb),front_tail=change[0],rear_tail=change[1],
        invalid_front=int((flags[:,0]==2).sum()),invalid_rear=int((flags[:,1]==2).sum()))

def rear_metrics(p,doc,q,ob,cmd,req,event,base):
    t=ob[:,0].astype(int)
    with np.load(p.parent.parent/'hold.npz') as f:
        active=((f['peak_xy']>.01)|(f['peak_spin']>.05))[160:]
    require(len(active)==len(t),'peak dimensions')
    part=np.flatnonzero((t>=event['ms']-2000)&(t<event['ms']+2000))
    result=dict(rear_check=0,comparison=0,closest_mm=None,seen_ms=None,exposure_ms=None,
        ready_ms=None,tip_ms=None,paired_ms=None,brake_ms=None,cmd_zero_ms=None,quiet_ms=None,clear_ms=None,restart_ms=None,continuity=0)
    if len(part):
        xy=np.array([world.marker(event,v) for v in t[part]])-q[1+part,:2]
        a=spacing.yaw(q[1+part])
        result['closest_mm']=float(1000*spacing.gap(xy[:,0]*np.cos(a)+xy[:,1]*np.sin(a),
                                                   xy[:,1]*np.cos(a)-xy[:,0]*np.sin(a)).min())
    i=first(ob[:,14]==1)
    if i is None:return result
    paired=int(t[i]);idx=int(ob[i,15])
    with np.load(p.parent.parent/'async.npz') as f:
        cap=f['capture'][idx];ready=float(cap[3]/1e6)
    from s2r_recovery.simulate import cost,delivery
    require(paired-20<ready<=paired and cap[4]==0 and cap[5]==1,'rear signal')
    tip,=delivery.tips(int(cap[3]),*cost()[idx+1],(0,1))
    i=first(t*1000000>=tip)
    seen=int(t[i])
    require(int(ob[i,12])==1,'missing early notice')
    result.update(paired_ms=paired,tip_ms=tip/1e6)
    with np.load(base) as f:
        match=(np.array_equal(f['command'][:i],cmd[:i]) and np.array_equal(f['plant'][:i,:7],q[2:2+i]))
    result.update(seen_ms=seen,ready_ms=ready,exposure_ms=int(cap[2]//1000000),comparison=int(match))
    stops=[a for a in doc['restarts'] if a[0]==seen]
    if len(stops)!=1:return result
    lo,hi,since=stops[0]
    b=hi//20
    quiet=stop_index(t,active,seen)
    zero=first((t>=seen)&(np.max(abs(cmd),axis=1)<1e-10))
    result.update(clear_ms=since,restart_ms=hi,brake_ms=hi-lo)
    if quiet is None or zero is None:return result
    ok=(i>0 and active[i-1] and ob[i-1,17] and ob[i,11] and not ob[i,13] and
        not ob[i:b,17].any() and not req[i:b].any() and not np.any(active[quiet:b]) and
        not np.any(cmd[zero:b]) and quiet+10<=b and i<=zero<b and hi-since>=2500 and
        hi-lo<8000 and ob[b:,17].any() and np.any(cmd[b:]))
    result.update(cmd_zero_ms=int(t[zero])-seen,quiet_ms=int(t[quiet])-seen,continuity=int(ok),
                  rear_check=int(ok and match and len(part)==200 and result['closest_mm']>0))
    return result

def score(args):
    root,spec,item=args
    group=root.name
    b,s,k=item['episode'][:3]
    r,votes=audit.score(args)
    p=root.parent/r['source']
    with patch.object(frames,'MAIN',root.parent),patch.dict(frames.PINS,{group:(len(spec['jobs']),sha(root/'设计.json'),sha(root/'回执.json'))}):
        info,delay=frames.score((group,item))
    for key in ['observed','arrived','pending','terminal_only','async_sha','front_alert','rear_alert',
                'unknown','median_latency_ms','p95_latency_ms']:r[key]=info[key]
    doc=load(p.with_name('review.json'))
    cfg=spec['cases'][b]['cfg']
    event=load(run.HERE/'场景.json')['events'][s] if group=='后向' else None
    with np.load(p) as z:
        q=np.vstack([z['warm'][-2:,:7],z['plant'][:,:7]])
        ob=z['observations'];cmd=z['command'];req=z['requested']
    r.update(check_frames(root.parent/info['source'],q,cfg['conditions'][k][s],event,scene.Room(cfg['maps'][s]),doc['start']))
    if event:
        base=root.parent/'空场'/p.relative_to(root)
        if not base.exists() and len(load(root/'回执.json'))==1:base=run.HERE/'空场'/p.relative_to(root)
        r.update(rear_metrics(p,doc,q,ob,cmd,req,event,base))
        correct=(r['rear_check'] and not r['front_alert'] and r['restarts']==1)
    elif group=='单穿':
        correct=(r['passed'] and r['strict500'] and r['graph8'] and r['alert8'] and
                 r['front_alert'] and not r['rear_alert'] and r['restarts']==1)
    else:correct=r['passed'] and not (r['front_alert'] or r['rear_alert'] or r['restarts'])
    require(r['frames']*2==r['exact_frames'] and r['rgb_complete'],'lost')
    r['mission_ok']=int(bool(r['complete'] and r['panels']==3 and r['signed']==r['steps'] and r['docked'] and r['swept']
                            and r['wall_m']>=.67 and not r['alarm_signed'] and not r['normal_blocked']))
    r['qualified']=int(bool(correct and r['mission_ok'] and not r['unknown']))
    return r,votes

def evaluate(root,out,n,subset=False):
    spec=run.plan(root.name)
    receipt=load(root/'回执.json')
    if subset:spec['jobs']=[x for x in spec['jobs'] if x in [i['episode'] for i in receipt]]
    require(spec==load(root/'设计.json') and spec['jobs']==[v['episode'] for v in receipt],'ledger')
    scene.compile_rays()
    with ProcessPoolExecutor(n) as pool:res=list(pool.map(score,[(root,spec,r) for r in receipt]))
    rows=[r for r,_ in res]
    votes=[r for _,group in res for r in group]
    out.mkdir(exist_ok=True)
    hashes={}
    for key,data in {root.name:rows,root.name+'签收':votes}.items():
        path=out/(key+'.csv')
        old.csv_out(path,data)
        hashes[path.name]=sha(path)
    write(out/(root.name+'.json'),dict(group=root.name,files=hashes,missions=len(rows),device=False,
        receipt=sha(root/'回执.json'),design=sha(root/'设计.json'),frames=sum(r['frames'] for r in rows)))
    print('MATCH',root.name,len(rows),len(votes),sum(r['qualified'] for r in rows),flush=True)
if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),'--subset' in sys.argv)
