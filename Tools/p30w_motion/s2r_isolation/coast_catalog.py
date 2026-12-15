"""Inventory pure rotation pulses on archived arbitration outputs."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from s2r_transfer.sessions import BASE,DEVICE,SOURCES,SHA,URDF,MS,match,decode,require,sha
from .coast import edges

ROOT=BASE/'P30W_运动采集'

def catalog(dest):
    lock={}
    sessions=[]
    pulses=[]
    require(sha(URDF)==SHA,'URDF')
    lookup={name[0]:k for k,name in SOURCES.items()}
    for d in sorted(ROOT.glob('*/raw')):
        root=d.parent
        path=root/'session.json'
        meta=json.loads(path.read_bytes())
        k=lookup.get(root.name,root.name.split('_')[0])
        if k in SOURCES:
            require(sha(path)==SOURCES[k][2][0] and match(k,meta),'identity '+k)
        require(meta['device']==DEVICE and meta['urdf_sha256']==SHA and meta['source_kind']=='real','device')
        lock[str(path.relative_to(BASE))]=sha(path)
        data=[]
        files=sorted(d.glob('*.jsonl.gz'))
        for f in files:
            lock[str(f.relative_to(BASE))]=sha(f)
            with gzip.open(f) as g:
                for line in g:
                    if b'latentos/mc/se2_velocity_command' in line:
                        _,_,topic,s=json.loads(line)
                        require(topic=='latentos/mc/se2_velocity_command','topic')
                        t,x=decode('cmd',bytes.fromhex(s))
                        data.append((t,x))
        z=dict(key=k,path=root.name,capture_id=meta['capture_id'],boot_id=meta['boot_id'],
               files=len(files),n=len(data),pure=0,mixed=0,straight=0)
        sessions.append(z)
        if data:
            t,c=map(np.array,zip(*data))
            activity=np.any(c!=0,axis=1)
            idx=np.flatnonzero(np.diff(np.r_[False,activity,False]))
            for i,j in idx.reshape(-1,2):
                if not c[i:j,2].any():
                    z['straight']+=1
                    continue
                if c[i:j,:2].any():
                    z['mixed']+=1
                    continue
                require(0<i<j<len(t) and len(edges(t[i-1:j+1],c[i-1:j+1]))==1,'unbounded')
                b=next((p for p in idx if p>j),len(t))
                rec=dict(session=k,on=int(t[i]),off=int(t[j]),bound=int(t[b] if b<len(t) else t[-1]),
                         sign=int(np.sign(c[i,2])),peak=float(np.max(abs(c[i:j,2]))),n=int(j-i),
                         max_ms=np.max(np.diff(t[i-1:j+1]))/MS)
                z['pure']+=1
                pulses.append(rec)
                print(k,rec)
        print(z)
    dest.write_text(json.dumps(dict(sessions=sessions,pulses=pulses,sha256=lock),ensure_ascii=False,indent=2))

if __name__=='__main__':
    catalog(Path(sys.argv[1]))
