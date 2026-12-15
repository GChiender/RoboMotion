"""Reconstruct signed internal records and compare original labels with a predicted global count offset."""
import json
from hashlib import sha256
from .history import canonical
from .history_delta import compare,digest,renamed
from .history_score import require

def parse(lines,expect):
    out={}
    for line in lines:
        require(line.endswith('\n'),'missing delimiter')
        digest=sha256(line[:-1].encode()).hexdigest()
        require(digest in expect and digest not in out,'unexpected record')
        value=json.loads(line)
        require(canonical(value)==line[:-1] and len(value)==2 and all(isinstance(v,dict) for v in value),'noncanonical detail')
        out[digest]=value
    require(out.keys()==expect,'incomplete details')
    return out

def labels(a,counter):
    ids=[p['track_id'] for p in a[1]['people']]
    require(len(set(ids))==len(ids) and all(type(i) is int and 0<i<=counter for i in ids),'invalid identity')
    return ids

def projected(a,remap):
    d=a[1]
    if 'detections' not in d:return d
    people=d['people']
    boxes=d['detections']
    refs=[q for q in boxes if 'track_id' in q]
    for x,y in zip(refs,people,strict=True):
        require({'track_id','bbox_xyxy','trail'}<=x.keys()<=y.keys() and
                canonical(x)==canonical({k:y[k] for k in x}),'detection is not a projection')
    return dict(d,detections=[dict(q,track_id=remap.get(q['track_id'],q['track_id'])) if 'track_id' in q else q for q in boxes])

def offset(a,b,new,old):
    require(type(new)==type(old)==int and 0<=old<=new,'counter')
    shift=new-old
    values=labels(a,new)
    prior=labels(b,old)
    mapping={i:i-shift for i in values if i>shift}
    changed=compare(a,b,mapping)
    equal_order=all(i in mapping for i in values) and [mapping[i] for i in values]==prior
    projected(b,{})
    image=projected(a,mapping)
    posthoc=equal_order and digest([a[0],renamed(image,'decision',mapping)])==digest(b)
    return dict(posthoc=posthoc,exact=changed['identical'],after=equal_order and changed['remapped'],shift=shift,n=len(values),fields=changed['fields'])
