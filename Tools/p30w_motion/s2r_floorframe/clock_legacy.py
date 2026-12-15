"""Earlier telemetry-only sources. Match complete states without nearest-time imputation."""
from pathlib import Path
import sys,gzip,hashlib,struct
from collections import defaultdict
from binascii import unhexlify
from multiprocessing import Pool
import numpy as np
from s2r_transfer.sessions import BASE,NAMES,TOPICS,SCHEMA,decode,order,sha,require
from .clock_scan import dump,put
from .clock_chain import match
from .clock_math import MS
LABELS={x.encode():k for x,k in TOPICS.items()}
LABELS[b'latentos/mc/cmd_candidate/gamepad']='pad'
for role in ('mc','hwi'):
    for key,suffix in [('imu','imu'),('state','joint_state'),('target','joint_command_mit')]:
        if role=='mc' and key=='target':continue
        LABELS[f'latentos/main/{role}/debug_{suffix}'.encode()]=role+'_'+key

def summary(scope,ts,hs,sz,u,k,r,physical=False):
    src=k.split('_')[1]
    vals=sz[src]
    debug=sz[k]
    if physical:
        vals=[v[:-32] for v in vals]
        debug=[v[:-32] for v in debug]
    a,b=ts[src],ts[k]
    idx=np.flatnonzero((b>=a[0]+50*MS)&(b<=a[-1]-50*MS))
    if not len(idx):return None
    matched=match(list(zip(a,vals)),[(b[j],debug[j]) for j in idx],r*MS)
    ok=matched>=0
    i,j=idx[ok],matched[ok]
    board=b[i]-a[j];host=hs[k][i]-hs[src][j]
    rank=a.searchsorted(b[i],'right')-1-j
    counts=np.unique(j,return_counts=True)[1]
    rec=dict(source=scope,topic=k,window_ms=r,fields='no_heart' if physical else 'all',total=len(b),included=len(idx),
            exact=len(i),ambiguous=(matched==-2).sum(),unmatched=(matched==-1).sum(),board_negative=(board<0).sum(),
            host_reverse=(host<0).sum(),last=(rank==0).sum(),one_back=(rank==1).sum(),more=(rank>1).sum(),
            distinct=len(counts),reuse=len(i)-len(counts),most=max(counts,default=0))
    for series,x in (('board',board),('host',host)):
        for field,v in zip(('min','p05','p50','p95','max'),np.percentile(x/MS,[0,5,50,95,100]) if len(x) else [None]*5):
            rec[series+'_'+field]=v
    return rec

def process(job):
    group,files=job
    times=defaultdict(list);hosts=defaultdict(list);values=defaultdict(list)
    nonzero=defaultdict(int)
    for f in files:
        for line in gzip.decompress(f.read_bytes()).splitlines():
            v=line.split(b',',3)
            key=LABELS.get(v[2].strip()[1:-1])
            if not key:continue
            wire=unhexlify(v[3].strip()[1:-2])
            kind=key.split('_')[-1]
            if kind=='pad':kind='cmd'
            if not times[key]:
                decode(kind,wire)
            mark,t=struct.unpack_from('<17sq',wire)
            require(mark==struct.pack('<4sBBHQb',b'LOCD',1,0,0,SCHEMA[kind],1) and t>0,'schema')
            if kind=='imu':
                require(len(wire)==132 and all(wire[i:i+9]==wire[16:25] for i in (25,58,91)),'IMU')
                data=wire[34:58]+wire[67:91]+wire[100:]
            elif kind=='cmd':
                data=wire[25:]
                nonzero[key]+=int(any(struct.unpack('<3d',data)))
            else:
                require(wire[25]==16 and len(wire)==(842 if kind=='state' else 1098),'joint schema')
                order(wire[26:298])
                data=wire[25:]
            times[key].append(t)
            hosts[key].append(int(v[1]))
            values[key].append(data)
    ts={k:np.array(a,dtype='i8') for k,a in times.items()}
    hs={k:np.array(a,dtype='i8') for k,a in hosts.items()}
    fields=sorted(LABELS.values())
    record=dict(source=group,compressed=len(files),**{k:len(times[k]) for k in fields},
        pad_nonzero=nonzero['pad'],cmd_nonzero=nonzero['cmd'],start=min(t[0] for t in ts.values()),
        stop=max(t[-1] for t in ts.values()),target_fields=len(set(v[:-32] for v in values['target'])))
    rows=[]
    for k in ts:require((np.diff(ts[k])>0).all() and (np.diff(hs[k])>=0).all(),('clock',group,k))
    for k in fields:
        if '_' not in k or k not in ts or k.split('_')[-1] not in ts:continue
        for r in (50,10):
            for drop in ((False,True) if k.endswith('target') else (False,)):
                z=summary(group,ts,hs,values,None,k,r,drop)
                if z:rows.append(z)
    print(group,record['cmd_nonzero'],record['target_fields'],len(rows),flush=True)
    return record,rows

def run(dest):
    files=sorted(BASE.glob('P30W_*/*/**/telemetry.jsonl.gz'))
    groups=defaultdict(list)
    rows=[];seen={}
    for f in files:
        group=f.parent.parent if f.parent.name.isdigit() else f.parent
        h=sha(f)
        scope=str(group.relative_to(BASE))
        rel=str(f.relative_to(BASE))
        if h not in seen:groups[scope].append(f)
        rows.append(dict(directory=scope,raw=rel,sha256=h,duplicate=seen.get(h,'')))
        seen.setdefault(h,rel)
    require(len(files)==58 and len(seen)==50,'inventory changed')
    with Pool(4) as pool:result=pool.map(process,list(groups.items()))
    dump(dest/'早期文件.csv',rows)
    dump(dest/'早期采集.csv',[rec for rec,table in result])
    dump(dest/'分发.csv',[r for rec,table in result for r in table])
if __name__=='__main__':run(Path(sys.argv[1]))
