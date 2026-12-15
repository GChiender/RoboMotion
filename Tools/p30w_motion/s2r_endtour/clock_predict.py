"""Freeze predicted output digests before looking at the extra time window."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import gzip, json
from .clock_core import (require,pin,read,save,sha,digest,write,load,canonical,PACKAGE,HERE,OLD,HISTORY,NEW,
                         PLAN,HISTORICAL,WARM,PREVIOUS,CURRENT,PERIOD,OUT,SIDES)

DETAILS='410531b4da7e279729ddf95916e9537a0c376090b482606b043b8378b453c8ef'
SUPPORT='ddd6c1b4e2281bf5790aea25f56009bee2571d3d6af1cfb80167b88c92d533bf'

def shifted(record,offset):
    require(type(offset) is int and offset>0,'counter offset')
    copy=deepcopy(record)
    d=copy[1]
    people=d['people']
    linked=[box for box in d['detections'] if 'track_id' in box]
    seen=set()
    for person,box,association in zip(people,linked,d['occupancy'],strict=True):
        number=person['track_id']
        require(type(number) is int and number>0 and number not in seen,'counter value')
        seen.add(number)
        require(set(box)<=set(person) and canonical(box)==canonical({k:person[k] for k in box}),'conflicting box')
        lane=association['evidence'].get('lane10')
        if lane is not None:
            require(type(lane.get('track_id')) is int and lane['track_id']==number,'lane binding')
            lane['track_id']+=offset
        person['track_id']+=offset
        box['track_id']+=offset
    return copy

def predict():
    pin(HERE/'plan.md',PLAN)
    base=read(pin(OLD/'整场.csv',HISTORICAL))
    expected={r['detail'+side] for r in base for side in SIDES}
    detail={}
    with gzip.open(pin(HISTORY/'原调度/内部.jsonl.gz',DETAILS)) as stream:
        for line in stream:
            key=sha256(line[:-1]).hexdigest()
            require(key not in detail and key in expected and line[-1:]==b'\n','identity table')
            item=json.loads(line)
            require(isinstance(item,list) and len(item)==2 and canonical(item)==line[:-1],'noncanonical')
            detail[key]=item
    require(detail.keys()==expected and len(base)==PREVIOUS+WARM,'historical coverage')
    cycles=read(pin(HISTORY/'正式/重关联.csv',SUPPORT))
    first=next(c for c in cycles if int(c['pairs'])==PERIOD)
    offset=int(first['new0'])+int(first['new2'])
    require(offset==1179,'different identity generation rate')
    extra=[]
    start=PERIOD-4465
    # The second full cycle starts after the initial partial cycle.
    have=0
    for i in range(start+PERIOD,CURRENT+WARM):
        p=base[i-PERIOD]
        row=dict(index=i-WARM,seq=i-WARM+7,measure_seq=int(p['seq']),reference=i-WARM-PERIOD,shift=offset)
        require(row['measure_seq']==(4465+i)%PERIOD,'wrong predecessor')
        for k in OUT:row[k]=p[k]
        for side in SIDES:
            k='detail'+side
            item=detail[p[k]]
            row[k]=digest(shifted(item,offset))
            row['nonempty'+side]=int(bool(item[1]['people']))
            require((row[k]!=p[k])==bool(row['nonempty'+side]),'shift was not visible')
        if i<len(base):
            require(all(row[k]==base[i][k] for k in OUT),'failed predecessor cycle test')
            have+=1
        else:extra.append(row)
    require(have==7327 and len(extra)==CURRENT-PREVIOUS==4484,'different split')
    return extra

def freeze():
    require(not (NEW/'整场.csv').exists(),'new output is already available')
    target=HERE/'预测'
    table=predict()
    require(not (NEW/'整场.csv').exists(),'pre-analysis window ended')
    target.mkdir(mode=0o700)
    f=target/'循环尾段.csv'
    save(f,table)
    info=dict(utc=datetime.now(timezone.utc).isoformat(),elapsed_source=HISTORICAL,plan=PLAN,
              code=sha(PACKAGE/'clock_predict.py'),core=sha(PACKAGE/'clock_core.py'),counter_sha=SUPPORT,
              records=DETAILS,history_checked=7327,tail_pairs=len(table),available=False,
              hash=sha(f),rear_nonempty=sum(x['nonempty0'] for x in table),front_nonempty=sum(x['nonempty2'] for x in table))
    write(target/'锁定.json',info)
    print(json.dumps(info,ensure_ascii=False))

if __name__=='__main__':freeze()
