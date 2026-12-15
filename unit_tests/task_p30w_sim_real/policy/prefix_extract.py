"""Only the four pinned development prefixes. No SDK subscription or hardware."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from command_audit import SESSION, SOURCE, TRIALS, MS, require, sha

HERE=Path(__file__).resolve().parent
OUT=SOURCE/'策略与实机指令复核/前置静立'
LABELS=('joint_names','imu_fields','target_fields')
STREAMS=('','raw_imu_','raw_target_')


def overlap(prefix,original,start,end):
    require(prefix.keys()==original.keys(),'schema mismatch')
    counts={}
    offsets=set()
    for key,x in prefix.items():
        y=original[key]
        if key not in LABELS:
            p=next((name for name in STREAMS[1:] if key.startswith(name[:-1])),'')
            def cut(w,v):
                h=w[p+'mono_ns']
                return v[(h>=start)&(h<end)]
            x,y=cut(prefix,x),cut(original,y)
            require(len(x)>0 and x.shape==y.shape,'missing overlap '+key)
            if key.endswith('_order'):
                diff=int(x[0]-y[0])
                offsets.add(diff)
                counts[p or 'state']=len(x)
                x=x-diff
        require(x.dtype==y.dtype and np.array_equal(x,y),'changed field '+key)
    require(len(offsets)==1 and len(counts)==3,'inconsistent ordering')
    return dict(order_offset=offsets.pop(),counts=counts)


def run(name,check):
    require(name in TRIALS,'undeclared input')
    sys.path.insert(0,str(HERE.parent))
    from extract import decode
    archive=SOURCE/'输入'/(name+'.npz')
    info=archive.with_suffix('.json')
    meta=json.loads(info.read_bytes())
    trial=meta['trial']
    require(trial['name']==name and trial['source']=='定向遥测实录' and meta['session']=='C'
            and trial['capture_id']==meta['capture_id']=='2de55b108fce4a01a1c92836c11f00aa'
            and sha(archive)==meta['native_sha256'],'unknown or changed input')
    raw=SESSION/'定向遥测实录/raw'
    pinned=sorted(Path(k) for k in meta['sha256'] if Path(k).parent==raw)
    require(pinned and all(p.resolve()==p and sha(p)==meta['sha256'][str(p)] for p in pinned),
            'unverified shard')
    zero=trial['start_ns']
    left=zero-1000*MS
    right=zero-50*MS
    data={k:np.asarray(v) for k,v in decode(pinned,left,right).items()}
    with np.load(archive,allow_pickle=False) as z:
        old=dict(z)
    report=overlap(data,old,zero-100*MS,right)
    require(all(data[p+'mono_ns'][0]-left<20*MS and data[p+'mono_ns'][-1]<right
                and np.all(np.diff(data[p+'send_ns'])>0) for p in STREAMS),'missing prefix')
    file=OUT/(name+'.npz')
    if not check:
        with file.open('xb') as f:
            np.savez_compressed(f,**data)
    with np.load(file,allow_pickle=False) as z:
        saved=dict(z)
    require(data.keys()==saved.keys() and all(np.array_equal(data[k],saved[k]) for k in data),
            'prefix readback mismatch')
    report.update(name=name,start=left,end=right,source_sha256=sha(info),
                  prefix_sha256=sha(file),raw=[p.name for p in pinned],
                  n=[len(data[p+'mono_ns']) for p in STREAMS],
                  max_board_gap_ms=[float(np.diff(data[p+'send_ns']).max()/MS) for p in STREAMS],
                  max_host_gap_ms=[float(np.diff(data[p+'mono_ns']).max()/MS) for p in STREAMS])
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    if not check:
        OUT.mkdir(exist_ok=False)
    for name in TRIALS:
        run(name,check)
