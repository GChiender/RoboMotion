"""Second implementation using raw offsets, all packets including 2s pads."""
from pathlib import Path
import hashlib
import gzip
import json
import sys

import numpy as np
from s2r_transfer import sessions as s

DEST = Path(sys.argv[1])
META = json.loads((DEST/'sessions.json').read_bytes())
STREAMS = {'latentos/imu':'imu', 'latentos/mc/se2_velocity_command':'cmd',
           'latentos/joint_command_mit':'target','latentos/joint_state':'state'}


def double(z, off, count):
    return np.frombuffer(z,dtype='<f8',count=count,offset=off)


def packet(z, k):
    if k=='imu':
        return np.r_[double(z,34,3),double(z,67,3),double(z,100,4)]
    if k=='cmd':
        return double(z,25,3)
    names = []
    i = 26
    for _ in range(16):
        width = int.from_bytes(z[i:i+4],'little')
        names.append(z[i+4:i+4+width].decode('ascii'))
        i += 4+width
    assert i==298 and names==s.NAMES
    n = 96 if k=='target' else 48
    return np.r_[double(z,i,n),np.frombuffer(z,dtype='<i2',offset=i+8*n)].reshape(-1,16).T


def compare(name):
    file = DEST/(name+'.npz')
    z = META['cases'][name]
    assert s.sha(file)==z['sha256']
    with np.load(file,allow_pickle=False) as w:
        d = dict(w)
    t0,t1 = int(d['start_ns']),int(d['end_ns'])
    folder = s.BASE/'P30W_运动采集'/z['session']
    counts = {k:0 for k in STREAMS.values()}
    all_mit, main_mit = hashlib.sha256(), hashlib.sha256()
    last = -1
    for path,digest in z['source_sha256'].items():
        assert s.sha(folder/path)==digest
        if path=='session.json':
            continue
        chunk = int(Path(path).name.split('.')[0])
        with gzip.open(folder/path) as stream:
            for no,record in enumerate(stream,1):
                wall,host,topic,wire = json.loads(record)
                if topic not in STREAMS:
                    continue
                k = STREAMS[topic]
                data = bytes.fromhex(wire)
                t = int.from_bytes(data[17:25],'little')
                if not t0-2_000_000_000<=t<t1+2_000_000_000:
                    continue
                if k!='cmd':
                    assert last<host
                    last=host
                i = counts[k]
                assert (chunk,no)==(d[k+'_chunk'][i],d[k+'_line'][i])
                assert (t,host,wall)==(d[k+'_board_ns'][i],d[k+'_host_mono_ns'][i],d[k+'_host_unix_ns'][i])
                assert host==d[k+'_host_ns'][i]
                assert packet(data,k).astype('<f8').tobytes()==d[k][i].tobytes()
                if k=='target':
                    all_mit.update(data)
                    if t0<=t<t1:
                        main_mit.update(data)
                counts[k]+=1
    assert all(counts[k]==len(d[k]) for k in counts)
    assert all_mit.hexdigest()==z['target_wire_sha256']
    assert main_mit.hexdigest()==z['action_target_wire_sha256']
    assert z['replay']['ok'] and z['action']['ok'] and z['full']['ok']==(name!='D27')
    assert s.audit(d,t0-40_000_000,t1+300_000_000)==z['replay']
    print(name,counts,main_mit.hexdigest(),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    assert s.sha(Path(s.__file__))==META['program_sha256']
    for name in s.CASES:
        compare(name)
