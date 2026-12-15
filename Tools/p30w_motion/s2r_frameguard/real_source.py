"""Only read sealed MJPG, metadata, and pinned SQLite main snapshots. No payload is saved."""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256, file_digest
from typing import NamedTuple
import sqlite3
import json
from pathlib import Path
import numpy as np
from s2r_camloop.boot_source import RAW,SETS,read,windows,require
from .real import motion,decode,delta

MJPG={'S':'14545320db7857612b285d72def88941505cb7119e6f6b07ce943282ba9c9a19',
      'D':'fe91463cce1767b279956f2147204c25d8fa740df5279b2367ec7aaebc0e258b',
      'C':'dbd120fc29e3629e1bd01501f2e242e9436f05904fffe1a38d91fadf895a0a15'}
DB={'C':'89294798f6972f598d25b1cc7583ef97a00e3c4e555ccccf06b5872860d8de29',
    'S':'bbcb6a33c17339663bc01aa1b5b6522efcceb6e5fb9cd2ec18e448b63c476f48',
    'D':'64bbd2ebe6df67abac2ff3038709ae6840a7e4080ec0d0b53814025d392cb5bf'}
LANES=('front','rear')


class Row(NamedTuple):
    seq:int
    mono:int
    stamp:int
    host:int
    path:Path
    pos:int
    size:int

    def data(self):
        with self.path.open('rb') as fd:
            fd.seek(self.pos)
            data=fd.read(self.size)
        require(len(data)==self.size and data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'),'jpeg offset')
        return data


def source(k):
    folder,pin=SETS[k]
    root=RAW/folder/'同步影像'
    meta,hashes=sha256(),sha256()
    groups=defaultdict(lambda: ({},{}))
    for i,cam in enumerate(('video2','video0')):
        for part in sorted((root/cam).glob('[0-9]*.jsonl')):
            file=part.with_suffix('.mjpg')
            require(file.resolve()==file,'link')
            with file.open('rb') as fd:
                digest=file_digest(fd,'sha256').hexdigest()
            hashes.update(f'{part.stem} {cam} {digest}\n'.encode())
            for r in map(json.loads,read(part,h=meta,root=root).splitlines()):
                lane=groups[(k+str(r['epoch']),r['boot_id'])][i]
                seq=r['sequence']
                require(r['jpeg_markers'] and seq not in lane,'bad source')
                lane[seq]=Row(seq,r['v4l2_mono_ns'],r['board_unix_ns'],r['host_rx_mono_ns'],
                              file,r['offset_bytes'],r['length_bytes'])
        read(root/cam/'events.jsonl',h=meta,root=root)
    require(meta.hexdigest()==pin and hashes.hexdigest()==MJPG[k],'source drift')
    db=root/'时间对齐/逐帧IMU.sqlite3'
    with db.open('rb') as fd:
        require(db.resolve()==db and file_digest(fd,'sha256').hexdigest()==DB[k],'db drift')
    return groups,db


def byte_check(name,streams):
    out=[]
    for side,lane in zip(LANES,streams):
        seq=list(lane)
        require(all(b>a for a,b in zip(seq,seq[1:])),'sequence')
        edges=[(a,b) for a,b in zip(seq,seq[1:]) if b==a+1]
        equal_length=[(a,b) for a,b in edges if lane[a].size==lane[b].size]
        equal=[b for a,b in equal_length if lane[a].data()==lane[b].data()]
        out.append(dict(run=name,side=side,frames=len(seq),edges=len(edges),gaps=len(seq)-len(edges)-1,
                        same_length=len(equal_length),same_jpeg=len(equal),seq='|'.join(map(str,equal))))
    return out


def paired(name,streams):
    f,b=streams
    seqs=sorted(f.keys()&b.keys())
    if name=='C1':
        intervals=windows()['C1'][1:]
        seqs=[s for s in seqs if 15000<=s<15600 or 75000<=s<75600
              or any(lo<=min(f[s].host,b[s].host) and max(f[s].host,b[s].host)<=hi
                     for _,_,lo,hi in intervals)]
    return [(f[s],b[s]) for s in seqs]


def groups(seq):
    cuts=np.flatnonzero(np.diff(seq)!=1)+1
    return [s for s in np.split(np.arange(len(seq)),cuts) if len(s)]


def states(db,boot,pairs,seq):
    result=np.full(len(seq),'gap',dtype='<U7')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as sql:
        tr,=sql.execute('SELECT DISTINCT transport FROM frames WHERE boot_id=?',(boot,)).fetchall()
        for ii in groups(seq):
            if len(ii)<3:
                continue
            lo=min(r.stamp for r in pairs[ii[0]])-100_000_000
            hi=max(r.stamp for r in pairs[ii[-1]])+100_000_000
            query='SELECT send_ns,wx,wy,wz,frozen FROM imu WHERE transport=? AND send_ns BETWEEN ? AND ? ORDER BY send_ns'
            vals=sql.execute(query,(tr[0],lo,hi)).fetchall()
            if not vals:
                result[ii[2:]]='unknown'
                continue
            t,x,y,z,frozen=map(np.array,zip(*vals))
            rms=np.sqrt(x*x+y*y+z*z)
            rms[frozen.astype(bool)]=np.nan
            for j in ii[2:]:
                result[j]=motion(t,rms,z,min(r.stamp for r in pairs[j-2]),max(r.stamp for r in pairs[j]))
    return result


def chunk(rows):
    it=iter(rows)
    before=decode(next(it).data())
    out=[]
    for row in it:
        current=decode(row.data())
        out.append(delta(before,current))
        before=current
    return out


def distances(pairs,seq,pool):
    data=np.full((len(seq)-1,2,4),np.nan)
    futures=[]
    for idx in groups(seq):
        for i in range(idx[0],idx[-1],128):
            end=min(idx[-1],i+128)
            for lane in range(2):
                f=pool.submit(chunk,[p[lane] for p in pairs[i:end+1]])
                futures.append((i,end,lane,f))
    for i,end,lane,f in futures:
        data[i:end,lane]=f.result()
    return data
