"""Independent replay of all four rays, exposure validity, mission traces and the common-mode boundary."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from s2r_hipphase.frame_delay import ROOT
from s2r_firstdiv.red_audit import robot, recover, classification
from s2r_obstruction.clear import audit as gap
from .sight_patrol import PREV,PIN,old,patrol,mask_live,proof,require,read,sha

REF=dict(clear='clear',low='low',silent_low='low',missing_low='low',missing_clear='common_clear',
         blind_low='common_low',stale='stale',common_low='low')
LABEL=('clear','occupied','uncertain','stale','missing')
THETA=np.abs((np.arange(360)+180)%360-180)

def references():
    source=PREV/'SHA256SUMS'
    require(sha(source)==PIN,'baseline version')
    signatures={k:v for v,k in (line.split('  ',1) for line in source.read_text().splitlines())}
    folder=PREV/'实跑'
    for path in (folder/'工单.csv',folder/'方案.json',PREV/'正式/压力分组.csv',Path(old.__file__)):
        require(sha(path)==signatures[str(path.relative_to(ROOT))],'baseline '+path.name)
    require(json.loads((folder/'方案.json').read_text())==old.stamp('all','all'),'prior revision')
    rows=read(folder/'工单.csv')
    table={(r['site'],r['case']):r for r in rows}
    require(len(table)==len(rows)==272,'baseline orders')
    return table

def decide(stamps,rays):
    n=len(stamps)
    require(stamps.shape==(n,4) and rays.shape==(n,4,2,360) and rays.dtype==bool
            and not (rays[:,:,0]&rays[:,:,1]).any(),'inconsistent observation')
    omitted=stamps<0
    require((stamps[omitted]==-1).all() and rays[:,:,0][omitted].all(),'missing sentinel')
    times=100*np.arange(n)
    a,b,h,c=(rays[:,k] for k in range(4))
    ab=np.maximum(classification(a,b),classification(h,h))
    side=classification(c,c)
    side[c[:,0,THETA<=90].any(axis=1)]=2
    severity=np.maximum(ab,side)
    severity[(stamps!=times[:,None]).any(axis=1)]=3
    severity[omitted.any(axis=1)]=4
    first=np.flatnonzero(severity)
    why,when=(LABEL[severity[first[0]]],int(times[first[0]])+40) if len(first) else ('clear',-1)
    return why,when,severity,ab,side

def exposure(case,k,stamps,rays):
    t=stamps.copy()
    x=rays.copy()
    if case=='stale':
        t[k,3]=t[k-1,3]
        x[k,3]=x[k-1,3]
    elif case.startswith('missing_'):
        t[k,3]=-1
        x[k,3,0]=True
        x[k,3,1]=False
    elif case=='blind_low':
        x[k,3,0,THETA<=60]=True
        x[k,3,1,THETA<=60]=False
    return t,x

def support(side,half,required=90):
    """Effect of losing all directions outside a smaller forward aperture."""
    unseen=side[0]|(THETA>half)
    if unseen[THETA<=required].any():return 'uncertain'
    hit=side[1]&~unseen
    return 'occupied' if (hit&np.roll(hit,1)).any() else 'clear'

def overlap(scene,extra,path):
    """Time bracket in ms on the original trajectory. Never simulate beyond a detected impact."""
    n=len(path)
    def first(key):
        lo,hi=0,n+1
        while hi-lo>1:
            mid=(lo+hi)//2
            outcome=gap(scene,extra,path[:mid],0)
            if key(outcome):hi=mid
            else:lo=mid
        return hi
    first_unknown=first(lambda x:not x['safe'])
    contact=first(lambda x:x['contact'])
    return (first_unknown-2)*20,((contact-1)*20 if contact<=n else None)

def body(view):
    return np.stack([view.blocked|view.lost,view.short])

def reconstruct(dest,row,case,onset,cap,stamps,rays):
    """Rebuild packets from qpos, pose logs and counterfactual observations only for scoring."""
    with np.load(dest/'trace.npz',allow_pickle=False) as store:
        state,control,sensors=[store[k] for k in ('state','control','sensors')]
    require(len(state)==len(control)+1 and control[0,0]==-3200 and sensors[159,0]==0 and
            np.array_equal(sensors[:,0],control[:,0]+20) and (np.diff(control[:,0])==20).all(),
            'trajectory clock')
    w=robot()
    scene=row[4][1]
    bg=scene['boxes']
    extra=row[4][2]['detour']['extra']
    fg=bg+extra
    require(all(box[-1]==.20 for box in extra),'low height')
    expected=np.empty_like(rays)
    grid=np.arange(0,int(sensors[-1,0])+1,100)
    require(len(grid)==len(stamps),'scan coverage')
    k=cap//100
    for j,t in enumerate(grid):
        i=160+5*j
        pose=state[i,[0,1,-1]]
        w.data.qpos[:]=recover(state[i],w.qi)
        local=sensors[i-1,1:4]
        require(sensors[i-1,0]==t,'time')
        visible=t>=onset and case not in ('clear','missing_clear')
        a=fg if visible and case=='low' else bg
        c=fg if visible and not (case=='common_low' and j==k) else bg
        # 0.45 m sees no 0.20 m foreground, even after onset.
        expected[j,0]=expected[j,1]=body(mask_live.frame(w,pose,local,scene,a,z=.12,mount=.40))
        expected[j,2]=body(mask_live.frame(w,pose,local,scene,bg,z=.45,mount=.40))
        expected[j,3]=body(mask_live.frame(w,pose,local,scene,c,z=.12,mount=(.40,.16)))
    ts=np.tile(grid[:,None],(1,4))
    ts,expected=exposure(case,k,ts,expected)
    require(np.array_equal(ts,stamps) and np.array_equal(expected,rays),'optical reconstruction')
    if case!='clear':return None
    # Persistent false background in all three low channels is observationally
    # identical to the clear run until dynamics change. Bracket that boundary.
    a=(onset+3200)//20
    path=state[a:,[0,1,-1]]
    lower,upper=overlap(scene,extra,path)
    witness=grid+40
    count=int(((grid>=cap)&(witness<=onset+lower)).sum())
    return dict(site=row[0],onset_ms=onset,last_safe_ms=lower,first_overlap_ms=upper,
                released_scans=count,clear_trace=sha(dest/'trace.npz'))

def check(args):
    folder,pair,rec,brake,ref=args
    event,row=pair
    site,case=event['site'],event['case']
    for box in row[4][2]['detour']['extra']:box[4]=.20
    dest=patrol.audit.folder_for(folder,event)
    for name,key in [('trace.npz','trace'),('log.json','log'),('sign.npz','rgb'),
                     ('receipts.json','receipt'),('rays.npz','tape')]:
        require(sha(dest/name)==rec[key],'artifact '+name)
    for key in ('rgb','receipt'):require(rec[key]==ref[key],'mission mismatch')
    log=json.loads((dest/'log.json').read_text())
    require(not log['hardware'] and log['offline'] and log['settled'] and log['site']==site,'mission')
    with np.load(dest/'rays.npz',allow_pickle=False) as z:
        stamps,bits=z['ms'],z['views']
    require(bits.dtype==np.uint8 and stamps.dtype==np.dtype('<i4') and
            sha256(stamps.tobytes()+bits.tobytes()).hexdigest()==rec['scan_sha'],'bit integrity')
    rays=np.unpackbits(bits,axis=-1).astype(bool)
    why,when,severity,ab,side=decide(stamps,rays)
    onset=int(event['solid_ms'])
    cap=(onset+99)//100*100
    k=cap//100
    require(log['outcome']==rec['outcome'] and len(stamps)==int(rec['frames'])==log['ms']//100+1
            and int(rec['ms'])==log['ms'] and int(rec['onset_ms'])==onset
            and int(rec['capture_ms'])==cap and int(rec['hazard'])==int(old.hazard(case)),'order chronology')
    require(why==rec['reason'] and when==int(rec['stop_ms']) and
            int(rec['decision_capture_ms'])==(-1 if when<0 else when-40),'replay mismatch')
    boundary=reconstruct(dest,row,case,onset,cap,stamps,rays)
    if when<0:
        require(not log['stop'] and log['outcome']=='complete' and brake is None,'grant')
        for f in (patrol.BASE/'巡检/normal'/dest.name).iterdir():
            require(sha(f)==sha(dest/f.name),'changed order '+f.name)
    else:
        event.update(stop_ms=when,capture_ms=when-40,reason=why)
        observed=proof(folder,event,row)
        require({k:'' if v is None else str(v) for k,v in observed.items()}==brake,'brake')
    first=LABEL[severity[k]]
    out=dict(rec,first=first,next_observation=LABEL[severity[k+1]],old_first=LABEL[ab[k]],
             c_first_ms=int(stamps[k,3]),c_missing=int(rays[k,3,0,THETA<=90].sum()),
             c_short=int(rays[k,3,1].sum()),c_hit=int(side[k]==1 and stamps[k,3]==cap),
             legacy_case=ref['case'],same_trace=int(rec['trace']==ref['trace']),
             same_log=int(rec['log']==ref['log']),same_receipt=1,all_rays=1,
             extra_ms=when-cap-40 if when>=0 else None)
    field=[]
    if case=='silent_low':
        for width in (45,60,75,90,120,180):
            field.append(dict(site=site,half_deg=width,decision=support(rays[k,3],width),
                              legacy=support(rays[k,3],width,60),
                              bearings=" ".join(str(int((v+180)%360-180)) for v in np.flatnonzero(rays[k,3,1])),
                              usable=int(rays[k,3,1,THETA<=width].sum())))
    return out,boundary,field
