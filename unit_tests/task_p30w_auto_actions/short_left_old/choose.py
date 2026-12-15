"""Old session C. Selection only sees timestamps and y."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import manual_strafe_audit as src

MS=1_000_000
D=600*MS
PRE=2000*MS
TARGET=.52


def runs(t,h,y):
    """Maximal y>0 constant plateaus. Half-open to the next packet, never over a break."""
    gaps=src.delays(t,h,100,100)
    boundaries=np.r_[0,np.flatnonzero((np.diff(y)!=0)|gaps)+1,len(y)]
    holds=[]
    for i,j in zip(boundaries,boundaries[1:]):
        k=j-1 if j==len(t) or gaps[j-1] else j
        if y[i]>0 and t[k]-t[i]>=D:
            holds.append((int(i),int(k)))
    return holds


def evaluate(data,start,stop):
    t,h,shard,ln=data['se2'].T
    mt,mh,_,_,beat,flags=data['mit'].T
    v=data['velocity']
    src.require(t[0]<=start<stop<=t[-1] and mt[0]<=start<stop<=mt[-1],'coverage')
    a,b=t.searchsorted([start,stop])
    i,j=mt.searchsorted([start,stop])
    x,y,w=v[a:b].T
    extra=(x!=0)|(w!=0)
    transitions=np.flatnonzero(np.diff(flags[i:j]))+i+1
    def packet(k):
        return dict(board_ns=int(t[k]),host_ns=int(h[k]),shard=int(shard[k]),line=int(ln[k]),
                    xyw=v[k].tolist())
    return dict(start_ns=int(start),stop_ns=int(stop),n=int(b-a),first=packet(a),last=packet(b-1),
                previous=packet(a-1),following=packet(b),
                xmin=float(x.min()),xmax=float(x.max()),ymin=float(y.min()),ymax=float(y.max()),
                x_nonzero=int((x!=0).sum()),yaw_nonzero=int((w!=0).sum()),
                y_reverse=int((y<0).sum()),mixed_y=int((extra&(y!=0)).sum()),
                contaminated=[packet(a+k) for k in np.flatnonzero(extra)],
                se2_breaks=int(src.delays(t[a:b],h[a:b],100,100).sum()),
                mit_breaks=int(src.delays(mt[i:j],mh[i:j],4,20).sum()),
                mit_heart_breaks=int((np.diff(beat[i:j])%200!=1).sum()),
                mit={src.LABELS[k+2]:int((flags[i:j]==k).sum()) for k in (-1,0,1)},
                mit_first=src.LABELS[flags[i]+2],mit_last=src.LABELS[flags[j-1]+2],
                mit_transitions=[dict(offset_ms=float((mt[k]-start)/MS),
                                      mode=src.LABELS[flags[k]+2]) for k in transitions])


def main(raw):
    idx=src.load(src.OUT/"index.json")
    meta=src.load(src.OUT/"sources.json")
    src.require(src.sha(src.OUT/"sources.json")==idx["sources.json"],"source index")
    sources=src.sources()
    data={}
    candidates=[]
    counts={}
    for name in sorted(n for n in sources if n.startswith('左横移_')):
        path=src.OUT/(name+".npz")
        src.require(src.sha(path)==idx[path.name],"cache changed")
        manifest,files=sources[name]
        for file in [src.SESSION/'分动作数据'/name/'manifest.json', *files]:
            src.require(src.sha(file)==meta['sha256'][str(file)],"source changed")
        with np.load(path) as p:
            d=data[name]={k:p[k] for k in p.files}
        t,h=d['se2'][:,:2].T
        y=d['velocity'][:,1]
        plateaus=runs(t,h,y)
        counts[name]={"se2":len(t),"plateaus":len(plateaus)}
        for a,b in plateaus:
            candidates.append(dict(name=name,start=int(t[a]),stop=int(t[b]),y=float(y[a]),
                                   error=float(abs(y[a]-TARGET)),duration_ms=float((t[b]-t[a])/MS)))
    candidates.sort(key=lambda r:(r["error"],r["start"],r["name"]))
    best=candidates[0]
    name=best["name"]
    # If every observed y is farther or equal, no time-weighted RMS window can do better.
    errors=[np.abs(d["velocity"][:,1]-TARGET).min() for d in data.values()]
    src.require(min(errors)==best["error"],"nonconstant candidates need a separate search")
    # Freeze y-only selection before reading x/yaw or MIT statistics.
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key in data if raw else [name]:
            direct=src.read(key,sources[key],pool)
            for field,arr in direct.items():
                src.require(np.array_equal(data[key][field],arr),"raw decoding mismatch")
    a,b=best['start'],best['stop']
    windows=dict(pre=(a-PRE,a),first_600=(a,a+D),post_600=(a+D,a+D+PRE),
                 whole=(a,b),last_600=(b-D,b),post_whole=(b,b+PRE))
    return dict(session=str(src.SESSION),target=TARGET,counts=counts,candidates=candidates,
                rule="constant positive y >=600ms by board, both gaps <=100ms, rank abs(y-.52), earliest start",
                selected=name,windows={k:evaluate(data[name],*v) for k,v in windows.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--all-raw',action='store_true')
    args=parser.parse_args()
    result=main(args.all_raw)
    dest=HERE/"result.json"
    if args.write:
        with dest.open("x") as out:
            json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
    else:
        src.require(result==src.load(dest),"report differs")
    print(result['counts'],result['candidates'][0])
    for name,w in result["windows"].items():
        print(name,w["n"],w["mixed_y"],w["mit"],w["se2_breaks"],w["mit_breaks"],w["mit_heart_breaks"])
