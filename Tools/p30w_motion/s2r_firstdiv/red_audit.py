"""Independent audit of the entire packed packet timeline and replay of the challenge exposure."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from s2r_floorframe import mask_live as optics
from s2r_floorframe.mask_model import recover
from s2r_hipphase.frame_delay import ROOT
from .red_patrol import PREV,PARENT,patrol,read,sha,require,proof,hazard

# References for checksum equality after restoring the legacy loss pattern.
REF=dict(clear='clear',low='low',single_clear='clear',single_low='low',
         common_low='glare',common_clear='empty',stale='stale',split_low='low')
# Original single-reader order facing the same exposure.
CONTROL=dict(REF,single_clear='empty',single_low='glare')
EXPECTED=dict(clear='clear',low='occupied',single_clear='clear',single_low='occupied',
              common_clear='uncertain',common_low='uncertain',stale='stale',split_low='occupied')

def references():
    manifest=PREV.parent/'SHA256SUMS'
    require(sha(manifest)==PARENT,'previous version')
    files={k:v for v,k in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    for p in (PREV/'巡检/工单.csv',PREV/'巡检/方案.json',Path(optics.__file__),Path(patrol.__file__)):
        require(sha(p)==files[str(p.relative_to(ROOT))],'prior '+p.name)
    require(json.loads((PREV/'巡检/方案.json').read_text())==patrol.stamp(),'prior policy')
    rows=read(PREV/'巡检/工单.csv')
    result={(r['site'],r['case']):r for r in rows}
    require(len(result)==len(rows)==204,'prior orders')
    return result

def classification(a,b):
    """0 clear, 1 occupied, 2 insufficient coverage. Last axes are [missing,short], ray."""
    lost=a[:,0]&b[:,0]
    near=a[:,1]|b[:,1]
    hit=(near&np.roll(near,1,axis=1)).any(axis=1)
    return np.where(lost[:,optics.FRONT].any(axis=1),2,hit.astype(int))

def decide(stamps,rays):
    n=len(stamps)
    require(stamps.shape==(n,3) and rays.shape==(n,3,2,360) and rays.dtype==bool and
            not (rays[:,:,0]&rays[:,:,1]).any(),'packet shape or invisible hit')
    grid=100*np.arange(n)
    bad=(stamps!=grid[:,None]).any(axis=1)
    a,b,h=(rays[:,i] for i in range(3))
    severity=np.maximum(classification(a,b),classification(h,h))
    severity[bad]=3
    when=np.flatnonzero(severity)
    if not len(when):return 'clear',-1
    first=int(when[0])
    return ('clear','occupied','uncertain','stale')[severity[first]],int(grid[first])+40

def stress(site,low,clear):
    """Challenge exposure only. Never extrapolate an altered decision beyond this sample."""
    shape=(512,360)
    rng=np.random.default_rng(int.from_bytes(sha256(site.encode()).digest()[:8],'little'))
    base=low[None]
    quiet=clear[None]
    def summary(name,a,b,ca,cb):
        severity=classification(a,b)
        return dict(site=site,condition=name,n=len(severity),
                    detected=int((severity==1).sum()),uncertain=int((severity==2).sum()),
                    release=int((severity==0).sum()),false_stop=int((classification(ca,cb)>0).sum()))
    def hide(group,lost):
        return np.stack((group[:,0]|lost,group[:,1]&~lost),axis=1)
    dark=hide(base,optics.FRONT[None])
    dim=hide(quiet,optics.FRONT[None])
    rows=[summary('lost_common',dark,dark,dim,dim),
          summary('silent_a',quiet,base,quiet,quiet),
          summary('silent_common',quiet,quiet,quiet,quiet)]
    left=rng.random(shape)
    right=rng.random(shape)
    for probability in (1,5,10,30):
        ma=(left<probability/100)&optics.FRONT
        mb=(right<probability/100)&optics.FRONT
        a,b=hide(base,ma),hide(base,mb)
        ca,cb=hide(quiet,ma),hide(quiet,mb)
        rows.append(summary('shared_%02d'%probability,a,a,ca,ca))
        rows.append(summary('independent_%02d'%probability,a,b,ca,cb))
    return rows

@lru_cache(maxsize=1)
def robot():
    from s2r_jointloop.mission import setup
    from .red_patrol import inputs
    _,row=inputs('all','clear')[0]
    return setup(dict(row[4][1],id=row[0]),'flat','fit1')[0]

def recreate(dest,t,row,active):
    with np.load(dest/'trace.npz',allow_pickle=False) as store:
        state,control,sensors=[store[k] for k in ('state','control','sensors')]
    i=(t+3200)//20
    require(len(state)==len(control)+1 and control[i,0]==sensors[i-1,0]==t and
            np.array_equal(sensors[:,0],control[:,0]+20) and
            (np.diff(control[:,0])==20).all(),'control clock')
    w=robot()
    w.data.qpos[:]=recover(state[i],w.qi)
    pose=state[i,[0,1,-1]]
    local=sensors[i-1,1:4]
    scene=row[4][1]
    boxes=scene['boxes']+(row[4][2]['detour']['extra'] if active else [])
    low,high=(optics.frame(w,pose,local,scene,boxes,z=z) for z in (.12,.45))
    require(not (low.lost|high.lost).any(),'unexpected pre-mask dropout')
    return np.array([[f.blocked,f.short] for f in (low,high)])

def restore(dest,row,case,t,stamps,rays,ref_sha):
    """Verify normal and injected bits separately. Rebuild the original two-plane hash."""
    k=t//100
    require(0<k<len(rays)-1,'missing support')
    expected=np.tile((100*np.arange(len(rays)))[:,None],(1,3))
    if case=='stale':expected[k,0]-=100
    require(np.array_equal(stamps,expected),'stamp challenge')
    require(np.array_equal(rays[:k,0],rays[:k,1]) and
            np.array_equal(rays[k+1:,0],rays[k+1:,1]),'off-schedule dropout')
    low,high=recreate(dest,t,row,hazard(case))
    a,b=low.copy(),low.copy()
    def erase(data,mask):
        data[0,mask]=True
        data[1,mask]=False
    if case in ('single_clear','single_low','common_clear','common_low'):erase(a,optics.FRONT)
    if case in ('common_clear','common_low'):erase(b,optics.FRONT)
    if case=='split_low':
        erase(a,optics.FRONT & (np.arange(360)%2==0))
        erase(b,optics.FRONT & (np.arange(360)%2==1))
    if case=='stale':a=rays[k-1,0]
    require(np.array_equal(rays[k],[a,b,high]),'recreated challenge')
    prior=np.zeros((len(rays),6,360),bool)
    prior[:,0]=rays[:,0,0]
    prior[:,2]=rays[:,0,1]
    prior[:,3]=rays[:,2,0]
    prior[:,5]=rays[:,2,1]
    prior[k,0]=low[0]
    prior[k,2]=low[1]
    if REF[case] in ('empty','glare'):
        prior[k,1]=optics.FRONT
        prior[k,2]&=~optics.FRONT
    require(sha256(prior.tobytes()).hexdigest()==ref_sha,'all-scan comparison')
    def occupied(v):
        return int((v[1]&np.roll(v[1],1)).any())
    return dict(a_missing=int(a[0,optics.FRONT].sum()),b_missing=int(b[0,optics.FRONT].sum()),
                joint_missing=int((a[0]&b[0]&optics.FRONT).sum()),a_hit=occupied(a),
                b_hit=occupied(b),high_hit=occupied(high),ab_hit=occupied(a|b),
                low_short=int(low[1].sum()),a_ms=int(stamps[k,0]),b_ms=int(stamps[k,1])),low

def check(args):
    folder,pair,rec,brake,ref,control=args
    event,row=pair
    site,case=event['site'],event['case']
    for box in row[4][2]['detour']['extra']:box[4]=.20
    dest=patrol.audit.folder_for(folder,event)
    for name,key in [('trace.npz','trace'),('log.json','log'),('sign.npz','rgb'),('receipts.json','receipt')]:
        require(sha(dest/name)==rec[key]==ref[key],'trajectory/observation mismatch '+site+' '+case+' '+key)
    require(sha(dest/'rays.npz')==rec['tape'],'packet digest')
    with np.load(dest/'rays.npz',allow_pickle=False) as z:
        stamps,bits=z['ms'],z['views']
    require(bits.dtype==np.uint8 and stamps.dtype==np.dtype('<i4') and
            sha256(stamps.tobytes()+bits.tobytes()).hexdigest()==rec['scan_sha'],'packet integrity')
    rays=np.unpackbits(bits,axis=-1).astype(bool)
    reason,stop=decide(stamps,rays)
    onset=int(event['solid_ms'])
    t=(onset+99)//100*100
    log=json.loads((dest/'log.json').read_text())
    require(log['hardware'] is False and log['offline'] and log['settled'] and log['site']==site,'mission')
    require(log['outcome']==rec['outcome']==ref['outcome'] and
            len(stamps)==int(rec['frames'])==log['ms']//100+1 and
            int(rec['ms'])==log['ms'] and int(rec['onset_ms'])==onset and
            int(rec['capture_ms'])==t and int(rec['hazard'])==int(hazard(case)),'order timing')
    require(reason==rec['reason']==EXPECTED[case] and
            stop==int(rec['stop_ms'])==(-1 if reason=='clear' else t+40),'decision')
    facts,low=restore(dest,row,case,t,stamps,rays,ref['scan_sha'])
    if stop<0:
        require(not log['stop'] and log['outcome']=='complete' and brake is None,'granted')
        for f in (patrol.BASE/'巡检/normal'/dest.name).iterdir():
            require(sha(f)==sha(dest/f.name),'changed original '+f.name)
    else:
        event.update(stop_ms=stop,capture_ms=t,reason=reason)
        observed=proof(folder,event,row)
        require({k:'' if v is None else str(v) for k,v in observed.items()}==brake,'brake recomputation')
    return dict(rec,**facts,legacy_case=control['case'],legacy_reason=control['reason'],
                legacy_stop_ms=control['stop_ms'],trajectory_ref=ref['case'],
                pose_checked=1,packet_checked=1,order_checked=1),low
