"""Historical main and directed recorder streams, exact comparisons by publication time."""
import gzip
import json
import struct
from functools import lru_cache
from pathlib import Path
import numpy as np
from s2r_transfer.sessions import BASE,MS,FIELDS,TOPICS,SOURCES,sha,require,decode
from .coast_catalog import ROOT

def track(f,lock):
    key=str(f.relative_to(BASE))
    dig=sha(f)
    require(lock.setdefault(key,dig)==dig,'source '+key)
    return f

def source(k):
    return ROOT/SOURCES[k][0]

def trials(lock):
    root=source('C')
    a=json.loads((root/'session.json').read_bytes())
    d=json.loads(track(root/'定向遥测实录/session.json',lock).read_bytes())
    out={}
    for p in sorted((root/'自动补录').glob('原地*')):
        trial=json.loads(track(p/'trial.json',lock).read_bytes())
        require(all(trial[k]==a[k] for k in ('capture_id','device','urdf_sha256','boot_id'))
                and trial['source_capture_id']==d['capture_id'],'trial source')
        meta=json.loads(track(p/'data/manifest.json',lock).read_bytes())
        require(meta['name']==p.name and meta['session']==str(root),'trial name')
        log=track(p/'data/arbitrated_se2.jsonl.gz',lock)
        with gzip.open(log) as h:
            packets=[json.loads(line) for line in h]
        t,u=map(np.array,zip(*(decode('cmd',bytes.fromhex(r['wire_hex'])) for r in packets)))
        require(np.array_equal(t,[r['send_time_ns'] for r in packets]),'trial stamp')
        active=np.flatnonzero(u[:,2])
        details=dict(trial=p.name,status=trial['execution_status'],reason=trial['reason'],
                     issues=json.dumps(meta['issues'],ensure_ascii=False,sort_keys=True),
                     goal=trial['target']['relative_yaw_deg'],nonzero=len(active))
        if len(active):
            on=int(t[active[0]])
            require(on not in out and active[-1]+1<len(t),'trial collision')
            details['off']=int(t[active[-1]+1])
            details['peak']=np.max(abs(u[:,2]))
            out[on]=details
        else:
            out[p.name]=details
    return out

@lru_cache(None)
def first(f):
    with gzip.open(f) as h:
        data=bytes.fromhex(json.loads(next(h))[3])
    return struct.unpack_from('<q',data,17)[0]

def files(folder,left,right):
    paths=sorted(folder.glob('*.jsonl.gz'))
    def locate(t):
        lo,hi=0,len(paths)
        while hi-lo>1:
            m=(lo+hi)//2
            if first(paths[m])<=t:lo=m
            else:hi=m
        return lo
    return paths[locate(left):locate(right)+1]

def stream(folder,left,right,lock):
    rows={k:[] for k in FIELDS}
    for f in files(folder,left-50*MS,right+50*MS):
        with gzip.open(track(f,lock)) as h:
            for line in h:
                wall,host,topic,payload=json.loads(line)
                if topic not in TOPICS:continue
                b=bytes.fromhex(payload)
                t,=struct.unpack_from('<q',b,17)
                if left<=t<right:
                    rows[TOPICS[topic]].append((t,host,b))
    return rows

def read(rec,limit,lock):
    root=source(rec['session'])
    start=rec['on']-80*MS
    main=stream(root/'raw',start,limit,lock)
    mirror=root/'定向遥测实录'
    form=json.loads(track(mirror/'session.json',lock).read_bytes())
    meta=json.loads((root/'session.json').read_bytes())
    require(all(form[k]==meta[k] for k in ('device','urdf_sha256','boot_id','source_kind')),'mirror')
    aux=stream(mirror/'raw',start,limit,lock)
    data={}
    coverage=[]
    for k,v in main.items():
        t,h,b=zip(*v)
        t,h=np.array(t),np.array(h)
        x=np.array([decode(k,r)[1] for r in b])
        require(np.min(np.diff(t))>0 and np.isfinite(x).all(),'stream')
        data[k]=(t,x,h)
        if k=='cmd':continue
        a={i:r for i,_,r in v if i>=rec['on']}
        d={i:r for i,_,r in aux[k] if i>=rec['on']}
        common=a.keys()&d.keys()
        coverage.append(dict(signal=k,main=len(a),mirror=len(d),matched=sum(a[i]==d[i] for i in common),
                             unequal=sum(a[i]!=d[i] for i in common)))
    return data,coverage
