"""Independent state-machine replay, no engine or output channel."""
from hashlib import sha256
import json

import numpy as np
from s2r_obstruction.source import HERE as OLD,read,sha,require,policy
from s2r_obstruction.optic import read_rgb
from .epoch import EpochGate
from .epoch_current import decide_current
from .epoch_sweep import situation

PARENT='18e255d118c50a69779436e924a6c9c3bf39b5b8f0378dc42f60efa6a8cf7dbe'


def exercise(changes=(),offsets=(0,),disturbance=''):
    result=[]
    gate=EpochGate()
    for i,t in enumerate(offsets):
        retry=(i==1)
        readings=[]
        versions=[]
        stamps=[]
        capture=[]
        for k in range(3):
            now=t+100*(k+1)
            c=now-100
            if retry and k==2:
                if disturbance=='restart':gate.reset(now-1)
                if disturbance=='duplicate':c-=100
                if disturbance=='latency':c-=26
            version,blocked=situation(False,changes,c)
            reading='closed' if blocked else 'open'
            if retry and k==2 and disturbance=='occluded':reading='unknown'
            capture.append(c)
            readings.append(reading)
            versions.append(str(version))
            stamps.append(now)
            gate.frame(now,c,version,reading)
        check=t+600
        age=1 if retry and disturbance=='delayed_map' else 0
        revision,current=situation(False,changes,check-age)
        out=decide_current(gate,check,check-age,revision,current)
        actual,b=situation(False,changes,check)
        result.append(dict(start=t,read_ms=' '.join(map(str,stamps)),frames=' '.join(map(str,capture)),
                           signals=' '.join(readings),frame_versions=' '.join(versions),decide_ms=check,
                           observed_ms=check-age,map_revision=revision,blocked=int(current),actual_version=actual,
                           actual_blocked=int(b),decision=out['decision'],reason=out['reason'],confirmed=out['count']))
    return result


def retries():
    cases=[('closed',(400,), (0,800), '', ('hold','replan')),
           ('blink',(400,500),(0,800),'',('hold','go')),
           ('persistent',(400,2600),(0,800,1600,2400,3200),'',('hold','replan','replan','hold','go')),
           ('brief_clear',(400,800,1010),(0,800,1600),'',('hold','hold','replan')),
           ('seam',(400,500,1400),(0,800,1600),'',('hold','hold','replan')),
           ('open',(),(0,),'',('go',))]
    cases.extend((issue,(400,500),(0,800,1600),issue,('hold','hold','go')) for issue in
                 ['restart','duplicate','latency','occluded','delayed_map'])
    for label,changes,times,disturbance,expected in cases:
        events=exercise(changes,times,disturbance)
        for event,want in zip(events,expected,strict=True):
            require(event['decision']==want,label)
            yield dict(scenario=label,changes=' '.join(map(str,changes)),expected=want,**event)


def archived():
    """Replay 30 logs tied to the parent trace and original RGB hashes."""
    require(sha(OLD.parent/'SHA256SUMS')==PARENT,'parent pin')
    rows=[r for r in read(OLD/'评估/工单.csv') if r['arm']=='wait' and r['mode']=='normal']
    require(len(rows)==len({r['family'] for r in rows})==30,'missing profile')
    cases=[('stable',(),0),('late',(400,),0),('blink',(400,500),0),
           ('missing_last',(599,),2),('future',(601,),0)]
    for row in rows:
        folder=OLD/row['folder']
        log=folder/'log.json'
        require(sha(log)==row['ledger'] and sha(folder/'trace.npz')==row['digest'],'binding')
        sign=json.loads(log.read_text())['sign']
        start=sign['ms']
        require(sign['decision']=='go' and sign['apply_ms']==start+600,'clock')
        with np.load(folder/'sign.npz',allow_pickle=False) as data:images=data['rgb']
        require(len(images)==3,'samples')
        tokens=[]
        for i,(image,sample) in enumerate(zip(images,sign['samples'],strict=True)):
            h=sha256(image.tobytes()).hexdigest()
            reading=read_rgb(image)['reading']
            require(sample['sha256']==h and reading=='open' and sample['ms']==start+100*i,'source')
            tokens.append((sample['ms'],reading,h))
        for label,changes,age in cases:
            g,h=EpochGate(),EpochGate()
            for c,reading,_ in tokens:
                g.frame(c+100,c,0,reading)
                h.frame(c+100,c,0,reading)
            tick=start+600
            ver,blocked=situation(False,changes,600-age)
            decision=decide_current(g,tick,tick-age,ver,blocked)
            legacy=h.decide(tick,tick-age,ver,blocked)
            actual,b=situation(False,changes,600)
            require(decision['decision']==('go' if not actual else 'hold'),'observation replay')
            yield dict(site=row['site'],family=row['family'],pattern=label,offset=start,
                map_ms=tick-age,decide_ms=tick,map_revision=ver,truth_revision=actual,truth_blocked=int(b),
                frozen=sign['decision'],fresh=policy(reading,blocked),review=legacy['decision'],
                atomic=decision['decision'],reason=decision['reason'],hashes=' '.join(z[2] for z in tokens))
