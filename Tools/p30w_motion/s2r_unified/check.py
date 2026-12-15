"""Replay from saved decoded pixels, delivery and body clocks, without the online detector."""
from io import BytesIO
from unittest.mock import patch
import numpy as np
from PIL import Image
from s2r_frameguard.audit import old,require,profile,sha,load,recompute
from .run import PRIOR

def setup(s,tag):
    r=load(next((PRIOR/'试验/clean/4/ok'/s).rglob('review.json')))['restarts'][0][1]
    spec={'cycle':(2,[70,85,95]),'odd':(2,[70,85,95,80,92,75,88]),
        'both':(3,[]),'front':(1,[]),'rear':(2,[])}
    if tag in spec:return r,7900,9900,*spec[tag]
    if tag=='releaseR':return r,r-360,r+1640,2,[]
    if tag in ('clear','startF','startR'):
        return r,500,2500 if tag=='clear' else 4500,{'startF':1,'startR':2,'clear':3}[tag],[]
    require(tag in ('clean','native','missing'),'scenario')
    return r,0,0,0,[]

def verify_images(root,tag,s,f,doc,d):
    if tag=='native':return old.camera(root,f,tag,doc,d)
    _,a,b,mask,levels=setup(s,tag)
    raw=profile('rx20')
    callbacks=(raw[:,2]+19999999)//20000000*20
    start=int(np.searchsorted(callbacks,a))
    class Independent(old.Room):
        def __init__(self,*args):
            super().__init__(*args)
            self.last={};self.count=[0,0]
        def frame(self,q,j,point=None):
            im=super().frame(q,j,point)
            k=self.count[j];self.count[j]+=1
            if a<=callbacks[k]<b and mask&(1<<j):
                if not levels:return self.last[j]
                buf=BytesIO()
                Image.fromarray(self.last[j]).save(buf,format='JPEG',quality=levels[(k-start)%len(levels)])
                with Image.open(BytesIO(buf.getvalue())) as frame:return np.asarray(frame)
            self.last[j]=im
            return im
    with patch.object(old,'sequence',lambda _:raw),patch.object(old,'Room',Independent):
        return old.camera(root,f,tag,doc,d)

def periods(pixels):
    # Each lag k must match across all 6-k positions in the window.
    n=len(pixels)
    out=np.zeros((n,2),int)
    for lag in (3,2,1):
        same=np.all(pixels[lag:]==pixels[:-lag],axis=-1)
        sums=np.vstack([np.zeros(2,int),np.cumsum(same,axis=0)])
        out[5:][(sums[6-lag:]-sums[:-(6-lag)])==6-lag]=lag
    return out

def monitor(root,tag,s,f,doc,v):
    raw=root/'单穿/unified.npz'
    with np.load(raw) as z:g=z['received'];checks=z['checks']
    with np.load(next(root.rglob(s+'-rgb.npz'))) as z:im=z['rgb'];clock=z['clock']
    with np.load(f.parent.parent/'async.npz') as z:u=z['updates'][30:]
    with np.load(root/'单穿/camera.npz') as z:q=z['pairs']
    rx=u[(u[:,4]==1)&(u[:,1]>=6)]
    n=len(rx)
    pairs=im.reshape(len(im)//2,2,-1)[:n]
    t=clock[::2,0].astype(int)[:n]
    i=t//20
    require(len(g)==n and n>=6 and np.array_equal(g[:,:2],rx[:,:2]) and
        np.array_equal(g[:,1],q[:n,0]-1) and np.array_equal(g[:,2],t) and
        np.array_equal(v[i,0],t),'timestamp')
    obs=np.c_[v[i,2:4],np.cumsum(v[:,5]*.02)[i]]
    require(np.array_equal(g[:,3:6],obs),'odometry')
    scores=recompute(pairs,t,g[:,0],obs,g[:,1],q[:n,4]/1e6)
    p=periods(pairs)
    gate=load(next(root.rglob(s+'-gate.json')))
    release=[r['t'] for r in gate if r['allowed']]
    require(release in ([],[3000]),'first release')
    armed=g[:,0]>release[0] if release else np.zeros(n,bool)
    repeat=(p[:,0]>0).astype(int)+2*(p[:,1]>0)
    hit=scores[:,2]|(armed*repeat)
    deny=(scores[:,0]>0)|(repeat!=0)|(np.arange(n)<5)
    first=np.flatnonzero(hit)
    if first.size:
        hit[first[0]:]=hit[first[0]]
        deny[first[0]:]=True
    require(np.array_equal(g[:,6:],np.c_[scores[:,:2],p,armed,hit,deny]),'incorrect receiver decision')
    denied=[]
    for tick,stage,serial,veto in checks:
        k=np.searchsorted(g[:,0],tick,side='right')-1
        require(k>=0 and serial==g[k,1]==v[tick//20,15] and tick%200==0
            and bool(veto)==deny[k] and (stage==1 and tick==3000 or
            stage==2 and v[tick//20-1,7]==1 and release),'handoff')
        if veto:denied.append(int(tick))
    waits=wait_proof(root,tag,v,g,pairs,doc) if tag in ('pauseR','pauseC') else {}
    suppressed=waits.get('deferred',[])
    require(len(denied)<=1 and all([r[0],2,r[1],0] in checks.tolist() or r[0] in suppressed
        for r in [(end,int(v[end//20,15])) for _,end,_ in doc['restarts']]),'unchecked resume')
    if tag=='native':require(len(checks)==0 and not release,'deadline recovery')
    else:require(checks[0,0]==3000 and checks[0,1]==1 and bool(release)!=bool(checks[0,3]),'opening')
    restart,a,b,mask,levels=setup(s,tag)
    at=np.flatnonzero((t>=a)&(t<b))
    require(not mask or (len(at)>0 and t[-1]>=b),'intervention')
    rx0=int(g[at[0],0]) if len(at) else None
    alarm=int(g[first[0],0]) if first.size else None
    event=denied[0] if denied else alarm
    side=period=None
    if event is not None:
        j=np.searchsorted(g[:,0],event,side='right')-1
        side=int(hit[j] if alarm==event else scores[j,0]|repeat[j])
        period=int(max(p[j]))
    found=bool(mask and event is not None and rx0<=event<=g[at[-1],0] and (side&mask)==mask)
    return dict(**{k:v for k,v in waits.items() if k!="deferred"},monitor=sha(raw),checked=n,prior_resume_ms=restart,
        first_rx=rx0,alert_ms=event,side=side,period=period,identified=int(found),
        from_rx_ms=event-rx0 if found else None,first_release=release[0] if release else None,
        checks=len(checks),handoff_veto=denied[0] if denied else None,
        repeat_windows=int((repeat!=0).sum()),repeat_motion=int((scores[:,2]!=0).sum()))

def wait_proof(root,tag,v,g,pairs,doc):
    """Replay the new-frame requirement directly from saved pixels and actuation."""
    file=root/'单穿/pause.npz'
    with np.load(file) as z:events=z['history']
    require(len(events)>0 and np.all(np.diff(events[:,0])>0),'missing decision history')
    f=next(root.rglob('trace.npz'))
    with np.load(f) as z:req=z['requested'];cmd=z['command']
    held={}
    deferred=[]
    timeout=None
    stop=old.first(v[:,7])
    k=None
    for t,b,n,blocked,allowed,same,result in events:
        i=t//20
        j=int(n-6)
        require(k is None or t==k+20,'wait gap')
        require(t==v[i,0] and n==v[i,15] and g[j,1]==n and g[j,6]==same
            and g[j,0]<=t and stop==b and (held or allowed and blocked and t%200==0),'wrong decision input')
        for side in range(2):
            if same&(1<<side):held[side]=j
            elif side in held and j>held[side] and not np.array_equal(pairs[held[side],side],pairs[j,side]):
                del held[side]
        expected=-1 if t-b>=8000 else int(not held)
        require(result==expected and bool(v[i,9])==bool(allowed and result==1),'wait logic')
        if result!=1:
            require(not v[i,17] and not req[i].any() and not cmd[i].any(),'unconfirmed motion')
            deferred.append(int(t))
        k=int(t) if result==0 else None
        if result<0:timeout=int(t)
    if k is not None:
        require(v[(k+20)//20,18]==1,'unclosed pause')
    restart=doc['restarts'][0][1] if doc['restarts'] else None
    after=old.first((v[:,0]>=stop)&(v[:,17]==1))
    if tag=='pauseR':require(after is None and not cmd[(stop+2000)//20:].any(),'rearmed under repeat')
    return dict(deferred=deferred,wait_sha=sha(file),wait_ticks=len(deferred),timeout_ms=timeout,
        motion_allowed_ms=after,graph_held_ms=20*sum(t>=restart for t in deferred) if restart else 0)
