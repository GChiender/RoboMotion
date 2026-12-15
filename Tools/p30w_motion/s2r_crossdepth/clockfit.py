"""Driver timing replay on frozen MuJoCo trajectories. No control state is mutated."""
from hashlib import sha256
from pathlib import Path
import json,math
import numpy as np
from .scene import HERE,require,sha,load
from .score import csvrows

NS=1_000_000
WINDOWS=('D7','D8','D9','D10')
CHECK='0720552376b2bd88ae1c7aeef543289d0a755b423e222aea19cd22fa7b220111'

def pair(first,last,front_dq,rear_dq):
    require(first<=front_dq and last<=rear_dq and np.isfinite([first,last,front_dq,rear_dq]).all(),'frame clock')
    return last-first,max(front_dq,rear_dq)-first

def table():
    from s2r_rgb.inputs import LIVE_RECORD as RAW
    INDEX=RAW.parents[1]/'P30W_动作整理'/RAW.name/'原始文件.sha256'
    PINS={INDEX:'aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c'}
    def checked(p,digests):
        require(p.resolve()==p and sha(p)==digests[str(p.relative_to(RAW))],'clock evidence')
        return p
    require(sha(INDEX)==PINS[INDEX],'source index')
    digests={p:h for h,p in (line.split('  ./',1) for line in INDEX.read_text().splitlines())}
    def camera(cam):
        out=[]
        for n in range(1,10):
            with checked(RAW/'同步影像'/cam/f'{n:07d}.jsonl',digests).open() as f:
                for line in f:
                    row=json.loads(line)
                    require(row['sequence']==len(out) and row['v4l2_flags']&0xe000==0x2000,'driver clock')
                    out.append(row)
        return out
    rows=[];h=sha256()
    src=HERE.parent/'twins/正式/近邻序列.csv'
    require(sha(src)=='16894c2f13fa8c312c7b5dfcdf702f067aa8fe52104bc287444d0c5cf9fc18e0','pair index')
    for i,(front,rear,q) in enumerate(zip(camera('video2'),camera('video0'),csvrows(src),strict=True)):
        t=front['v4l2_mono_ns'];u=rear['v4l2_mono_ns']
        d=front['board_dequeue_mono_ns'];e=rear['board_dequeue_mono_ns']
        h.update(f'{i},{t},{u},{d},{e}\n'.encode())
        require(front['boot_id']==rear['boot_id'] and i==int(q['seq']) and t==int(q['front_v4l2_ns']) and
              (u-t)==int(q['rear_minus_front_us'])*1000,'pair mismatch')
        if q['front_window']==q['rear_window'] and q['front_window'] in WINDOWS:
            offset,lag=pair(t,u,d,e)
            rows.append(dict(window=q['front_window'],seq=i,front_v4l2_ns=t,rear_v4l2_ns=u,front_dq_ns=d,
                  rear_dq_ns=e,offset_ms=offset/NS,lag_ms=lag/NS))
    require(h.hexdigest()==CHECK and len(rows)==401,'real clock pin')
    return rows

def fit(rows):
    result=[]
    for key,baseline in [('offset_ms',-4.),('lag_ms',None)]:
        ref=float(np.median([r[key] for r in rows if r['window']=='D7']))
        for window in [*WINDOWS,'D8-10']:
            v=np.array([r[key] for r in rows if (r['window']==window or window=='D8-10' and r['window']!='D7')])
            result.append(dict(quantity=key,window=window,n=len(v),median=float(np.median(v)),p05=float(np.percentile(v,5)),
                p95=float(np.percentile(v,95)),old_mae=None if baseline is None else float(np.abs(v-baseline).mean()),
                d7_value=ref,d7_mae=float(np.abs(v-ref).mean()),d7_max=float(np.abs(v-ref).max())))
    return result

def align(rows,window):
    block=[r for r in rows if r['window']==window]
    require(len(block)>=2 and all(y['seq']==x['seq']+1 for x,y in zip(block,block[1:])),'nonconsecutive')
    start=block[0]['front_v4l2_ns']-7000*NS
    return [(r['seq'],r['front_v4l2_ns']-start,r['rear_v4l2_ns']-start,max(r['front_dq_ns'],r['rear_dq_ns'])-start) for r in block]

def interp(q,ns):
    i,r=divmod(ns,20*NS)
    require(0<=i<len(q)-1,'pose extrapolation')
    t=r/(20*NS)
    if r==0:return q[i]
    x=q[i]*(1-t)
    x[:3]+=q[i+1,:3]*t
    x[3:]+=q[i+1,3:]*(-t if q[i,3:]@q[i+1,3:]<0 else t)
    x[3:]/=np.linalg.norm(x[3:])
    return x

def tick(ns):
    return 20*((ns+20*NS-1)//(20*NS))

def render(folder,site,arm,records):
    from s2r_lighting.scene import Room
    from s2r_scenecam.rating import foreground
    from s2r_blind.audit import scores
    f=folder/'试验'/arm/'ok'/site
    spec=load(f/'单穿/设计.json')
    b,s,k=spec['jobs'][0][:3]
    cfg=spec['cases'][b]['cfg']
    c=cfg['conditions'][k][s]
    room=Room(cfg['maps'][s])
    path,=f.rglob('trace.npz')
    start=load(path.with_name('review.json'))['start']
    with np.load(path) as z:q=np.vstack((z['warm'][-1,:7],z['plant'][:,:7]))
    with np.load(path.parents[1]/'async.npz') as z:capt=z['capture'][6:]
    file,=f.rglob(site+'-rgb.npz')
    with np.load(file) as z:rgb=z['rgb'][140:344];clk=z['clock'][140:344]
    out=[];events=[]
    for window in ['sim',*WINDOWS]:
        stamps=([(i,i*100*NS,(i*100-4)*NS,int(capt[i,3])) for i in range(70,172)]
                if window=='sim' else align(records,window))
        images=[]
        for seq,t,u,ready in stamps:
            require(max(t,u)<=ready,'negative latency')
            for cam,ns in enumerate((t,u)):
                im=room.frame(interp(q,ns),cam,foreground(c,None,ns/NS,start))
                images.append(im)
        images=np.array(images)
        raw,votes=scores(images,True)
        if window=='sim':
            require(np.array_equal(rgb,images) and np.array_equal(clk[:,2:].T,[raw,votes]),'pixel check')
        first=next((i for i,x in enumerate(votes[::2]) if x==1),None)
        seq,t,_,ready=stamps[first] if first is not None else (None,)*4
        out.append(dict(site=s,arm=arm,window=window,count=len(stamps),front_hits=int(np.sum(votes[::2]==1)),
            rear_hits=int(np.sum(votes[1::2]==1)),unknown=int(np.sum(votes==2)),sequence=seq,
            frame_ms=t/NS if seq is not None else None,earliest_ms=ready/NS if seq is not None else None,
            tick_ms=tick(ready) if seq is not None else None,hash=sha256(images.tobytes()).hexdigest()))
        for j,(seq,t,u,ready) in enumerate(stamps):
            if not c['reference']-3900<=t/NS<=c['reference']+1700:continue
            events.append(dict(site=s,arm=arm,window=window,seq=seq,front=t,rear=u,available=ready,
                      tick=tick(ready),front_vote=int(votes[2*j]),rear_vote=int(votes[2*j+1])))
    for r in out:
        r['shift_ms']=None if None in (r['tick_ms'],out[0]['tick_ms']) else r['tick_ms']-out[0]['tick_ms']
    return out,events
