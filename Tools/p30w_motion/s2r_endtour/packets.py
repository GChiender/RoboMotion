"""Read every closed telemetry object from the verified local recording vault."""
from pathlib import Path
import binascii,struct,gzip,hashlib,json,sys,math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_transfer.sessions import TOPICS,SCHEMA,order,LIMIT
from s2r_sameworld.audit import load,output
from . import vault
from .source import HERE,require
SIZES={'state':842,'target':1098,'imu':132,'cmd':49}
HEAD={k:struct.pack('<4sBBHQb',b'LOCD',1,0,0,v,1) for k,v in SCHEMA.items()}
NAMES={b'"'+k.encode()+b'"':v for k,v in TOPICS.items()}
UNPACK={k:struct.Struct('<'+v).unpack_from for k,v in dict(state='48d',target='96d',imu='bq3dbq3dbq4d',cmd='3d').items()}
def valid(data,k):
    if len(data)!=SIZES[k] or not data.startswith(HEAD[k]):raise ValueError('schema')
    t=struct.unpack_from('<q',data,17)[0]
    if t<=0:raise ValueError('clock')
    if k in ('state','target'):
        if data[25]!=16:raise ValueError('joint count')
        order(data[26:298])
        vals=UNPACK[k](data,298)
    else:
        vals=UNPACK[k](data,25)
        if k=='imu' and (vals[:2]!=(1,t) or vals[5:7]!=(1,t) or vals[10:12]!=(1,t)):
            raise ValueError('imu time')
    if not all(map(math.isfinite,vals)):raise ValueError('nonfinite')
    return t

def anomaly(ts,limit):
    diff=np.diff(np.array(ts,dtype='i8'))
    return int((diff<=0).sum()),int((diff>limit*1000000).sum()),int(diff.max(initial=0))

def segment(row):
    idx=row['id']; file=vault.ROOT/'objects'/f'{idx:06d}'
    require(file.resolve()==file and file.is_file(),'redirect')
    data=file.read_bytes()
    require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],'object changed')
    counts=defaultdict(list)
    tag=dict(sid=row['sid'],chain=row['rel'].split('/')[0],id=idx,segment=int(Path(row['rel']).name[:6]))
    bad=[];n=0
    try:lines=gzip.decompress(data).splitlines()
    except (OSError,EOFError):return [],[dict(**tag,line=0,reason='gzip')]
    for n,z in enumerate(lines,1):
        try:
            wall,host,key,hexdata=z.split(b',',3)
            if not wall.startswith(b'[') or not hexdata.startswith(b'"') or not hexdata.endswith(b'"]') or not wall[1:].isdigit() or not host.isdigit():raise ValueError('record')
            k=NAMES[key]
            payload=binascii.unhexlify(hexdata[1:-2])
            t=valid(payload,k)
            status=0
            if k=='target':
                status=int(payload[-32:]!=payload[-2:]*16 or int.from_bytes(payload[-2:],'little')>=200)
            elif k=='state':status=int(payload[-32:]!=b'\0'*32)
            counts[k].append((t,int(host),status))
        except (KeyError,ValueError,struct.error,IndexError) as exc:
            why=str(exc) if type(exc) is ValueError and str(exc) in ('schema','clock','record','joint count','nonfinite','imu time','joint labels') else 'decode'
            bad.append(dict(**tag,line=n,reason=why))
    result=[]
    if n==0:bad.append(dict(**tag,line=0,reason='empty'))
    for k,values in sorted(counts.items()):
        t,h,flags=zip(*values)
        # Velocity observations use a distinct, descriptive 100 ms gap band.
        limit=LIMIT.get(k,100)
        rev,gap,longest=anomaly(t,limit)
        rev_h,host_gap,wait=anomaly(h,20)
        result.append(dict(**tag,topic=k,packets=len(values),first_ns=t[0],last_ns=t[-1],first_host=h[0],last_host=h[-1],
            cutoff_ms=limit,nonincrease=rev,late=gap,max_ns=longest,host_nonincrease=rev_h,host_late=host_gap,host_max_ns=wait,flagged=sum(flags)))
    return result,bad

def finish(rows,errors,dest):
    groups=defaultdict(list);seams=[];totals=[]
    for r in rows:groups[r['sid'],r['chain'],r['topic']].append(r)
    for (s,c,t),rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:r['segment'])
        header=dict(sid=s,chain=c,topic=t)
        local=[]
        for x,y in zip(rs,rs[1:]):
            dt=y['first_ns']-x['last_ns'];dh=y['first_host']-x['last_host']
            local.append(dict(**header,left=x['id'],right=y['id'],step=y['segment']-x['segment'],board_ns=dt,host_ns=dh,
                    nonincrease=int(dt<=0),late=int(dt>x['cutoff_ms']*1000000),host_late=int(dh>20000000),host_nonincrease=int(dh<=0)))
        seams.extend(local)
        totals.append(dict(**header,parts=len(rs),packets=sum(x['packets'] for x in rs),
            flagged=sum(x['flagged'] for x in rs),**{k:sum(x[k] for x in rs+local) for k in ('nonincrease','late','host_nonincrease','host_late')}))
    dest.mkdir()
    for name,table in [('分片',rows),('边界',seams),('数据流',totals),('隔离',errors)]:
        if table:output(dest/(name+'.csv'),table)
    summary=dict(files=len({x['id'] for x in rows+errors}),rows=sum(x['packets'] for x in totals),errors=len(errors),
           failed_files=len({x['id'] for x in errors}),rejected_files=len({x['id'] for x in errors if x['line']==0}),
           streams=len(totals),flagged=sum(x['flagged'] for x in totals),
           by_topic={k:sum(x['packets'] for x in totals if x['topic']==k) for k in SIZES})
    print(summary,flush=True)
    with (dest/'汇总.json').open('x') as f:json.dump(summary,f,indent=2)
def run(dst,workers):
    anchor=load(HERE/'本地原始锚点.json')
    path=vault.ROOT/'manifest.json'
    require(vault.digest(path)==anchor['sha256'] and load(HERE/'原始恢复/回读.json')['verified_bytes']==anchor['bytes'],'invalid digest')
    allrows=load(path);vault.layout(allrows)
    items=[r for r in allrows if r['category']=='telemetry']
    require(len(items)==3394,'shard count')
    rows=[];errors=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,failed) in enumerate(pool.map(segment,items,chunksize=3),1):
            rows.extend(data);errors.extend(failed)
            if i%200==0:print('checked',i,len(errors),flush=True)
    finish(rows,errors,dst)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
