"""Independent audit of the first-station permission interval, not full navigation."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from s2r_obstruction.source import require,sha
from s2r_obstruction.optic import read_rgb
from .epoch import EpochGate
from .epoch_current import decide_current

CHANGES={'stable':(), 'late':(400,), 'reopen':(400,2600), 'blink':(400,500), 'stale':()}


def release(events,mark,last,allowed):
    steps=[e for e in events if e['ms']>=mark]
    require(all(x['ms']<y['ms'] for x,y in zip(steps,steps[1:])),'event order')
    require(len(steps)>=2 and steps[0]['ms']==mark and steps[0]['status']=='HOLD'
            and steps[1]['ms']==mark+200 and steps[1]['status']=='CANCELLED'
            and steps[0]['job']==steps[1]['job'],'cancellation')
    old=steps[0]['job']
    require(all(e['job']!=old for e in steps[2:]),'obsolete mission')
    if not allowed:
        require(len(steps)==2,'unexpected retry')
        return -1
    grants=[e for e in steps if e['status']=='ACCEPTED']
    require(grants,'missing route grant')
    at=grants[0]['ms']
    checks=[e for e in steps[2:] if e['ms']<=at]
    require(at>=last+2400 and len(checks)==13,'insufficient clearance time')
    for i,e in enumerate(checks):
        expected='ACCEPTED' if i==12 else 'QUEUED' if i==11 else 'HOLD'
        require(e['status']==expected and e['stopped'] and last+i*200==e['ms']
                and e['ok']==(1<=i<=11) and e['job']==grants[0]['job'],'reissue')
    return at

def review_one(folder):
    """Check the archived evidence. Do not infer passage from route completion."""
    log=folder/'log.json'
    doc=json.loads(log.read_text())
    site,mode=doc['site'],doc['mode']
    require(folder.name==site+'_'+mode and mode in CHANGES and doc['offline']
            and not doc['hardware'],'scope')
    boards=doc['boards']
    mark=dict(site=site,mode=mode,outcome=doc['outcome'],log_sha=sha(log),
              trace_sha=sha(folder/'trace.npz'),review_count=len(boards),frames=3*len(boards))
    if not boards:
        return dict(**mark,first=-1,restart=-1,next_grant=-1,held_ticks=0,corroborated=0),[]
    with np.load(folder/'trace.npz',allow_pickle=False) as package:
        sensors=package['sensors']
        controls=package['control']
    with np.load(folder/'sign.npz',allow_pickle=False) as package:images=package['rgb']
    require(len(images)==mark['frames'],'frame count')
    zero=boards[0]['start']
    last=boards[-1]['ms']
    changes=[(zero+lag,i+1) for i,lag in enumerate(CHANGES[mode]) if zero+lag<=doc['ms']]
    require(changes==list(map(tuple,doc['changes'])),'changed version chronology')
    require(np.all(np.diff(sensors[:,0])==20) and np.all(np.diff(controls[:,0])==20),'sample times')
    expected=np.zeros(len(sensors))
    for ms,version in changes:expected[sensors[:,0]>=ms]=version
    require(np.array_equal(expected,sensors[:,7]),'version timeline')
    def state(t):
        i=(t-int(sensors[0,0]))//20
        require(0<=i<len(sensors) and sensors[i,0]==t,'missing observation')
        return int(expected[i]),bool(sensors[i,5])
    results=[]
    gate=EpochGate()
    for j,b in enumerate(boards):
        begin,now=b['start'],b['ms']
        require(now-begin==600 and len(b['captures'])==3,'read clock')
        stamps=[]
        for k,r in enumerate(b['captures']):
            t=begin+k*100
            ver,_=state(t)
            _,still=state(t+100)
            img=images[j*3+k]
            digest=sha256(img.tobytes()).hexdigest()
            reading=read_rgb(img)['reading']
            require((r['ms'],r['version'],r['reading'],r['hash'])==(t,ver,reading,digest),'pixel evidence')
            obs=gate.frame(t+100,t,ver,reading,still=still)
            require(obs['count']==r['count'] and obs['decision']=='hold','premature permission')
            stamps.append((t,ver,reading,digest))
        stamp=zero+300 if mode=='stale' else now
        revision,stopped=state(now)
        seen_revision,_=state(stamp)
        # The stale condition has no physical layer change in this simulation.
        blocked=seen_revision==1
        decision=decide_current(gate,now,stamp,seen_revision,blocked,stopped)
        require((stamp,revision,blocked,decision['decision'],decision['reason'])==
                (b['stamp'],b['current'],b['blocked'],b['decision'],b['reason']),'decision replay')
        issue=decision['decision']!='hold'
        if issue:
            word='closed' if blocked else 'open'
            require(now==stamp and stopped and all(v==revision and w==word for t,v,w,h in stamps),
                    'counterexample to freshness')
        voted={word for _,_,word,_ in stamps}
        uncontested=next(iter(voted)) if len(voted)==1 else 'unknown'
        prior={('open',False):'go',('closed',True):'replan'}.get((uncontested,stamps[0][1]==1),'stop')
        require(prior==b['legacy'],'legacy binding')
        results.append(dict(site=site,mode=mode,idx=j,first=begin,now_ms=now,map_ms=stamp,
                    map_revision=revision,first_revision=stamps[0][1],blocked=int(blocked),
                    hashes=' '.join(h for t,v,word,h in stamps),decision=decision['decision'],
                    reason=decision['reason'],legacy=b['legacy'],prior_unsafe=int(
                        b['legacy']=='go' and (revision!=stamps[0][1] or stamp!=now or blocked))))
    first=zero+600
    if results[0]['decision']=='hold':
        released=release(doc['events'],first,last,len(doc['plans'])>1)
        require(released<0 or results[-1]['decision']!='hold','overridden stop')
        if released>=0:require(state(released)[0]==results[-1]['map_revision'],'changed during clearance')
        restart=last if released>=0 else -1
    else:
        require(mode=='stable','unexpected initial authorization')
        grants=[e['ms'] for e in doc['events'] if e['status']=='ACCEPTED' and e['ms']>=first]
        released=grants[0] if grants else -1
        restart=-1
    end=released if released>=0 else doc['ms']
    held=controls[(controls[:,0]>=zero)&(controls[:,0]<end)]
    require(len(held)*20==end-zero and np.all(held[:,2:8]==0),'nonzero during hold')
    return dict(**mark,first=first,restart=restart,next_grant=released,held_ticks=len(held),
                corroborated=1),results
