"""Replay previously indexed stereo windows. Never load a device or train a model."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import PIL
from s2r_unified.real_run import (cv2, np, emit, decode, source, usable, MJPG, SETS, DB)
from s2r_unified.real_long import Streams
from s2r_unified.real_long_run import patterns

from .real import extract, Monitor, COUNT

PARENT = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_unified/real'
SPLIT = {'正式/分组.csv':'7b712b44debe63b5739ccf5b56613045121b64c8b788f624ddd78a8a640fa105',
         '长周期/逐窗.csv':'21105422037c6094aefb573ecd79faae2c5469f246c349f4f10846b89b4d98f4'}
SIDES = {'front': (0,), 'rear': (1,), 'both': (0,1)}


def indexed(name):
    path = PARENT/name
    if sha256(path.read_bytes()).hexdigest() != SPLIT[name]:
        raise ValueError('split drift')
    with path.open() as f:
        return list(csv.DictReader(f))


def windows():
    rows = {}
    for row in indexed('正式/分组.csv'):
        rows[row['run'],int(row['first'])] = row['cohort'],row['state'],{}
    for row in indexed('长周期/逐窗.csv'):
        if row['max_lag'] != '8' or row['mode'] not in ('vary','distinct'):
            continue
        i = int(row['first_seq'])
        schedule = patterns(i)[row['mode']]
        if schedule != tuple(map(int,row['qualities'].split('|'))):
            raise ValueError('schedule drift')
        _,_,base = rows.setdefault(('C1',i), ('long',row['states'],{}))
        base[row['mode'],row['target']] = row['at']
    if len(rows) != 138:
        raise ValueError('split count')
    used = set()
    for name,start in rows:
        span = {(name,j) for j in range(start,start+21)}
        if used.intersection(span):
            raise ValueError('overlap')
        used.update(span)
    return rows


def signature(data):
    return extract(data),sha256(decode(data)[2]).digest()


def recode(img,q):
    ok,buf = cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,q])
    if not ok:
        raise ValueError('jpeg encode')
    return signature(buf.tobytes())


def trial(arg):
    name,start,cohort,state,baseline,pairs = arg
    sched = patterns(start)
    extra = name == 'S1' or (name=='D1' and cohort=='dev' and state=='turn')
    controls = {'raw':(), 'live_vary':sched['vary'], 'live_distinct':sched['distinct']}
    faults = {k:sched[k] for k in ('vary','distinct')}
    if extra:
        controls['live_low'] = (10,15,20,25)*5
        faults['flicker'] = sched['vary']
    if not all(usable(pairs)[1:]) or pairs[0][0].seq != start:
        raise ValueError('gap')
    stamps = [tuple(x.mono for x in p) for p in pairs]
    times = [max(x) for x in stamps]
    anchor = [decode(r.data())[1] for r in pairs[0]]
    seq = {m:[] for m in controls}
    for i,pair in enumerate(pairs):
        raw = tuple(r.data() for r in pair)
        seq['raw'].append(tuple(signature(x) for x in raw))
        live = [decode(x)[1] for x in raw]
        for m,qualities in controls.items():
            if qualities:
                seq[m].append(tuple(recode(x,qualities[i-1]) for x in live) if i else seq['raw'][0])
    cache = {}
    for m,qualities in faults.items():
        seq[m] = [seq['raw'][0]]
        for i,q in enumerate(qualities):
            shift = int(m=='flicker' and i%2==0)
            if (q,shift) not in cache:
                cache[q,shift] = tuple(recode(cv2.add(x,(1,1,1,0)) if shift else x,q) for x in anchor)
            seq[m].append(cache[q,shift])
    traces,events = [],[]
    base = dict(run=name,cohort=cohort,state=state,first=start,last=start+20)
    scores = {}
    for m,data in seq.items():
        monitor,old = Monitor(),Streams()
        scores[m] = np.zeros((21,2,2),dtype=bool)
        for i,pair in enumerate(data):
            features,codes = zip(*pair)
            scores[m][i,0] = old.update(start+i,stamps[i],codes)
            scores[m][i,1] = monitor.add(start+i,stamps[i],features)
            traces.append(dict(**base,mode=m,seq=start+i,front_ns=stamps[i][0],rear_ns=stamps[i][1],
                               q=(controls.get(m) or faults.get(m))[i-1] if i and m!='raw' else '',
                               n_front=monitor.counts[0],n_rear=monitor.counts[1],
                               old_front=int(scores[m][i,0,0]),old_rear=int(scores[m][i,0,1]),
                               dct_front=int(scores[m][i,1,0]),dct_rear=int(scores[m][i,1,1])))
    # Each side depends solely on its own current and earlier images. Both lanes share
    # exactly the same source stamps and sequence checks under every intervention.
    for m in faults:
        for tag,sides in SIDES.items():
            for j,method in enumerate(('lag8','dct','union')):
                a = scores[m][:,j] if j < 2 else scores[m].any(axis=1)
                raw = scores['raw'][:,j] if j < 2 else scores['raw'].any(axis=1)
                found = np.flatnonzero(a[:,sides].all(axis=1))
                at = int(found[0]) if len(found) else None
                if j==0 and baseline and str(at or '') != baseline[m,tag]:
                    raise ValueError('baseline drift')
                events.append(dict(**base,mode=m,target=tag,rule=method,
                                   healthy_hit=int(len(sides)==1 and raw[:,1-sides[0]].any()),
                                   at=at or '',elapsed_ns=times[at]-times[1] if at else '',
                                   hit=int(at is not None)))
    return events,traces


def run(out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out.mkdir(parents=True,exist_ok=False)
    rows=windows()
    records,logs=[],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key in 'SDC':
            streams,_ = source(key)
            for (name,_),lanes in streams.items():
                args = [(name,start,cohort,state,baseline,
                         [(lanes[0][i],lanes[1][i]) for i in range(start,start+21)])
                        for (run,start),(cohort,state,baseline) in rows.items() if run==name]
                for events,traces in pool.map(trial,args):
                    records.extend(events)
                    logs.extend(traces)
                print(name,len(args),len(records),len(logs),flush=True)
    if len(records)!=2628 or len(logs)!=15162:
        raise ValueError('missing results')
    emit(out,'逐窗',records)
    emit(out,'冲突',logs)
    meta = dict(sources=SETS,mjpg=MJPG,clock=DB,index=SPLIT,coeffs=COUNT,tolerance=0.6,
                ppm=300,seed='20261213+first_seq',numpy=np.__version__,cv2=cv2.__version__,PIL=PIL.__version__)
    (out/'来源.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
