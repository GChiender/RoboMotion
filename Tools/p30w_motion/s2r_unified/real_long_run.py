"""Long-lag experiment from disjoint raw camera frames. Paired by epoch and sequence only."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from .real_long import Streams
from .real_run import cv2, np, emit, decode, source, states, transcode, usable, PREVIOUS
from s2r_frameguard.real_source import MJPG, DB, SETS

STARTS = (20000,50000,95000,115000)
Q = (70,85,95,80,92,75,88)


def patterns(seq):
    """All frames re-encoded from the same original, never from an earlier recompression."""
    rng=np.random.default_rng(20261213+seq)
    schedule=[]
    while len(schedule)<20:
        q=int(rng.choice([v for v in Q if not schedule or v!=schedule[-1]]))
        schedule.extend([q]*int(rng.integers(1,4)))
    return {'q4':(Q[:4]*5), 'q7':(Q*3)[:20], 'distinct':tuple(range(70,90)),
            'vary':tuple(schedule[:20])}


def codes(entry):
    index,pair=entry
    each=[]
    for r in pair:
        _,image,rgb=decode(r.data())
        q7=transcode(image,Q[index%7])
        each.append((sha256(rgb).digest(),sha256(q7).digest()))
    return tuple(zip(*each))


def replay(pairs, series):
    monitor=Streams()
    out=[]
    for (a,b),imgs in zip(pairs,series,strict=True):
        decision=monitor.update(a.seq,(a.mono,b.mono),imgs)
        out.append([len(monitor.histories[0]),*decision])
    return np.array(out,dtype=np.int64)


def controls(start,pairs,series,label):
    scores=replay(pairs,series)
    for cap in (3,8):
        for width in (6,7,8,9,10,11):
            ok=scores[:,0]>=width
            subset=scores[ok,1:]
            flagged=(subset>0)&(subset<=cap)
            yield dict(start=start,input=label,max_lag=cap,min_samples=width,eligible=int(ok.sum()),
                       front=int(flagged[:,0].sum()),rear=int(flagged[:,1].sum()),
                       either=int(flagged.any(axis=1).sum()),both=int(flagged.all(axis=1).sum()))


def trial(args):
    start,segment,original,kinds=args
    times=np.array([max(a.mono,b.mono) for a,b in segment])
    seq=segment[0][0].seq
    choices=patterns(seq)
    images=[decode(r.data())[1] for r in segment[0]]
    table={q:tuple(sha256(transcode(image,q)).digest() for image in images)
           for q in sorted(set().union(*choices.values()))}
    group='|'.join(sorted(set(kinds[2:])))
    rows=[]
    for mode,schedule in choices.items():
        for tag,side in (('front',[0]),('rear',[1]),('both',[0,1])):
            frames=[list(pair) for pair in original]
            for i,q in enumerate(schedule,1):
                for j in side:
                    frames[i][j]=table[q][j]
            scores=replay(segment,frames)
            for cap in (3,8):
                active=(scores[:,1:]>0)&(scores[:,1:]<=cap)
                detected=np.flatnonzero(active[:,side].all(axis=1))
                n=int(detected[0]) if len(detected) else None
                rows.append(dict(block=start,first_seq=seq,last_seq=segment[-1][0].seq,
                                 states=group,target=tag,mode=mode,qualities='|'.join(map(str,schedule)),
                                 max_lag=cap,hit=int(n is not None),at=n if n else '',
                                 src_time_ns=int(times[1]),hit_time_ns=int(times[n]) if n else '',
                                 elapsed_ns=int(times[n]-times[1]) if n else '',
                                 hit_lags='|'.join(str(scores[n,j+1]) for j in side) if n else '',
                                 clean_side_hit=int(len(side)==1 and active[:,1-side[0]].any())))
    return rows


def cases(start,pairs,frames,kinds):
    good=usable(pairs)
    i=n=0
    while i+21<=len(pairs) and n<16:
        j=i+21
        if not all(good[i+1:j]):
            i+=1
            continue
        yield start,pairs[i:j],frames[i:j],kinds[i:j]
        n+=1
        i=j
    if n!=16:
        raise ValueError('not enough complete donors')


def run(out, groups, db):
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    (boot,streams),=((boot,streams) for (name,boot),streams in groups.items() if name=='C1')
    old=set()
    with (PREVIOUS/'解码范围.csv').open() as f:
        for r in csv.DictReader(f):
            if r['run']=='C1':
                old.update(range(int(r['start']),int(r['end'])+1))
    index,obs,results=[],[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in STARTS:
            ids=range(start,start+1000)
            if old.intersection(ids):
                raise ValueError('C1 camera samples overlap')
            old.update(ids)
            pairs=[(streams[0][i],streams[1][i]) for i in ids]
            kinds=states(db,boot,pairs,np.asarray(ids))
            frames,cycle=zip(*pool.map(codes,enumerate(pairs)))
            for label,images in [('untouched',frames),('liveQ7',cycle)]:
                obs.extend(controls(start,pairs,images,label))
            for (a,b),kind,raw,current in zip(pairs,kinds,frames,cycle):
                index.append(dict(block=start,seq=a.seq,front_ns=a.mono,rear_ns=b.mono,state=kind,
                                  front=raw[0].hex(),rear=raw[1].hex(),
                                  q7front=current[0].hex(),q7rear=current[1].hex()))
            for rows in pool.map(trial,cases(start,pairs,frames,kinds)):
                results.extend(rows)
            print('C1',start,len(index),len(results),flush=True)
    emit(out,'逐窗',results)
    emit(out,'未冻结',obs)
    emit(out,'逐帧',index)
    (out/'来源.json').write_text(json.dumps(dict(mjpg=MJPG['C'],db=DB['C'],meta=SETS['C'],
                              previous=sha256((PREVIOUS/'解码范围.csv').read_bytes()).hexdigest(),
                              seed='20261213 + donor sequence',numpy=np.__version__,cv2=cv2.__version__),
                              ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),*source('C'))
