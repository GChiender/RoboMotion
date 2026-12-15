"""Decode the archived telemetry header, published target counter, and source clocks."""
import gzip,hashlib,json,struct
from multiprocessing import Pool
from array import array
import numpy as np
from s2r_transfer.sessions import DEVICE,URDF,SHA,SOURCES,SCHEMA,require,sha
from s2r_camloop.boot_source import SETS,RAW

LOC={**{n:v[0] for n,v in SOURCES.items()},'S':SETS['S'][0],'P':SETS['P'][0],'R':'静态只读_20261212T092625Z'}
TOPICS={b'"latentos/imu"':'imu',b'"latentos/joint_state"':'state',b'"latentos/joint_command_mit"':'target'}
HEAD={k:b'"'+struct.pack('<4sBBHQb',b'LOCD',1,0,0,SCHEMA[k],1).hex().encode() for k in TOPICS.values()}
SIZES=dict(imu=268,state=1688,target=2200)
REPEATED={struct.pack('<h',i).hex().encode()*16:i for i in range(200)}

def read(job):
    label,idx,path=job
    data=path.read_bytes()
    out={k:array('q') for k in TOPICS.values()}
    for line,row in enumerate(gzip.decompress(data).split(b'\n'),1):
        if not row:continue
        _,host,k,z=row.split(b',',3)
        name=TOPICS.get(k)
        if not name:continue
        if len(z)+1!=SIZES[name] or not z.startswith(HEAD[name]):
            raise ValueError(('schema',label,idx,line))
        t=struct.unpack('<q',bytes.fromhex(z[35:51].decode()))[0]
        counter=0
        if name=='target':
            counter=REPEATED.get(z[-66:-2],-1)
        elif name=="state":
            counter=int(z[-66:-2]!=b"0"*64)
        elif name=='imu':
            if z[35:51]!=z[53:69] or z[35:51]!=z[119:135] or z[35:51]!=z[185:201]:
                raise ValueError('IMU sensor timestamps')
        out[name].extend((t,int(host),idx,line,counter))
    return hashlib.sha256(data).hexdigest(),{k:np.frombuffer(v,np.int64).reshape(-1,5) for k,v in out.items()}

def source(label):
    root=RAW/LOC[label]
    files=sorted((root/'raw').glob('*.jsonl.gz'))
    s=root/'session.json'
    e=root/'events.jsonl'
    info=json.loads(s.read_text())
    require(info['device']==DEVICE and info['urdf_sha256']==SHA and info['source_kind']=='real','device')
    if label in SOURCES:require(sha(s)==SOURCES[label][2][0],'session hash')
    events=[json.loads(r) for r in e.read_text().splitlines()]
    spans=[]
    start=None
    for row in events:
        if row['event']=='transport_up':
            require(start is None,'nested connection')
            start=row['host_mono_ns']
        elif row['event'] in ('transport_down','capture_stop') and start is not None:
            spans.append((start,row['host_mono_ns']))
            start=None
    require(spans and start is None,'connection epochs')

    jobs=[]
    for idx,f in enumerate(files,1):
        require(f.resolve()==f and f.name==f'{idx:06d}.jsonl.gz','shards')
        jobs.append((label,idx,f))
    return jobs,spans,dict(session=label,folder=LOC[label],meta=sha(s),events=sha(e),count=len(jobs))

def sources(workers=8):
    require(sha(URDF)==SHA,'robot URDF')
    with Pool(workers) as pool:
        for label in 'DABRSPC':
            jobs,spans,pins=source(label)
            dig=hashlib.sha256()
            payload={k:[] for k in TOPICS.values()}
            for i,(pin,chunk) in enumerate(pool.imap(read,jobs),1):
                if label in SOURCES and i in SOURCES[label][2]:require(SOURCES[label][2][i]==pin,'shard pin')
                dig.update(f'{i:06d}.jsonl.gz {pin}\n'.encode())
                for k,v in chunk.items():payload[k].append(v)
            pins['raw']=dig.hexdigest()
            arrays={k:np.concatenate(v) for k,v in payload.items()}
            del payload
            yield label,spans,pins,arrays
