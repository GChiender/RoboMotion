"""Real P30W imagery with controlled frame replacement. No actuator path."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
try:
    import cv2
except ModuleNotFoundError as exc:
    if exc.name != 'cv2':
        raise
    # Both local envs use CPython 3.11. Leave the active interpreter and NumPy first.
    sys.path.append(str(Path.home()/'miniconda3/envs/isaaclab/lib/python3.11/site-packages'))
    import cv2

from s2r_frameguard.real import decode
from s2r_frameguard.real_source import source, paired, states, MJPG, DB, SETS
from s2r_frameguard.real_run import donors, reserve
from .real import Content, extras

PREVIOUS = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_frameguard/real/正式'
MODES = {'copy': (), 'q2': (85,95), 'q3': (70,85,95), 'q4': (70,85,95,80)}
RULES = ('exact3', 'mad050', 'exact6', 'period6')


def signature(jpeg):
    return decode(jpeg)[2]


def transcode(image, quality):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return signature(data.tobytes())


def signatures(pair):
    return tuple(signature(row.data()) for row in pair)


def usable(pairs):
    return [False] + [all(x.seq+1 == y.seq and 0 < y.mono-x.mono < 150_000_000
                          for x,y in zip(a,b)) for a,b in zip(pairs,pairs[1:])]


def evaluate(pairs, data):
    """One independent stream per run and intervention, aligned event end times."""
    tracker = Content()
    count = np.zeros(len(data), np.int64)
    alarms = np.zeros((len(data),2,4), bool)
    previous = None
    prior_diff = None
    for i,(pair, images) in enumerate(zip(pairs, data, strict=True)):
        codes = tuple(sha256(image).digest() for image in images)
        loops = np.array(tracker.add(pair[0].seq, tuple(x.mono for x in pair), codes))
        count[i] = len(tracker.last)
        alarms[i,:,2] = loops == 1
        alarms[i,:,3] = loops > 0
        if count[i] >= 2:
            diff = np.array([cv2.norm(a,b,cv2.NORM_L1)/a.size for a,b in zip(previous,images)])
            if count[i] >= 3:
                alarms[i,:,0] = (diff == 0) & (prior_diff == 0)
                alarms[i,:,1] = (diff <= .5) & (prior_diff <= .5)
            prior_diff = diff
        previous = images
    return alarms, count


def observed(name, pairs, data, label):
    pred, count = evaluate(pairs,data)
    for j, rule in enumerate(RULES):
        for width in ([3,6] if j<2 else [6]):
            eligible = count >= width
            hits = pred[eligible,:,j]
            yield dict(run=name, input=label, rule=rule, width=width,
                       windows=int(eligible.sum()), front=int(hits[:,0].sum()),
                       rear=int(hits[:,1].sum()), either=int(hits.any(axis=1).sum()),
                       both=int(hits.all(axis=1).sum()))


def split(name, seq, state, pairs):
    first = list(donors(seq,state,pairs))
    groups = [('dev', k, i) for k,i in first]
    if name=='D1':
        extra = reserve(first,list(donors(seq,state,pairs,limit=len(seq))))
        groups += [('prior_turn', k,i) for k,i in extra]
        special = extras([i for _,_,i in groups], state, usable(pairs))
        groups += [('review', k,i) for i,k in special]
    for cohort,file in [('dev','注入窗口.csv'),('prior_turn','D追加转动窗口.csv')]:
        with (PREVIOUS/file).open() as f:
            expected = [(r['state'],int(r['seq'])) for r in csv.DictReader(f) if r['run']==name]
        if [(k,int(seq[i])) for c,k,i in groups if c==cohort] != expected:
            raise ValueError(f'{name} changed {cohort} windows')
    return groups


def inject(base, pairs, data):
    """Keep both timestamps and indices. The real side stays untouched in one-sided cases."""
    images = [decode(r.data())[1] for r in pairs[0]]
    bank = [{q: transcode(im,q) for q in MODES['q4']} for im in images]
    t = [max(x.mono for x in pair) for pair in pairs]
    for mode, cycle in MODES.items():
        for name, sides in [('front',[0]),('rear',[1]),('both',[0,1])]:
            trial = [list(frame) for frame in data]
            for i in range(1,len(data)):
                for side in sides:
                    trial[i][side] = (bank[side][cycle[(i-1)%len(cycle)]]
                                      if cycle else data[0][side])
            hits,_ = evaluate(pairs, trial)
            for j,rule in enumerate(RULES):
                alarms = hits[:,:,j]
                ids = np.flatnonzero(alarms[:,sides].all(axis=1))
                i = int(ids[0]) if len(ids) else None
                yield dict(**base, mode=mode, target=name, rule=rule, detected=int(i is not None),
                           at=i if i is not None else '', trigger_seq=pairs[i][0].seq if i is not None else '',
                           delay_ns=t[i]-t[1] if i is not None else '',
                           healthy_hit=int(len(sides)==1 and alarms[:,1-sides[0]].any()))


def live_cycle(i_pair):
    i,pair = i_pair
    return tuple(transcode(decode(row.data())[1], MODES['q3'][i%3]) for row in pair)


def emit(dest,name,rows):
    with (dest/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(out, long_out=None):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out.mkdir(parents=True, exist_ok=False)
    results,controls,index,windows = [],[],[],[]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for key in 'SDC':
            print('validate',key,flush=True)
            opens,db=source(key)
            if key == "C" and long_out is not None:
                from .real_long_run import run as long_run
                long_run(long_out,opens,db)
            for (name,boot),streams in opens.items():
                pairs=paired(name,streams)
                seq=np.array([a.seq for a,b in pairs])
                state=states(db,boot,pairs,seq)
                print('decode',name,len(pairs),flush=True)
                data=list(workers.map(signatures,pairs))
                controls.extend(observed(name,pairs,data,'unedited'))
                for pair,images,kind in zip(pairs,data,state):
                    a,b=pair
                    index.append(dict(run=name,seq=a.seq,front_mono_ns=a.mono,rear_mono_ns=b.mono,
                                    front_sha256=sha256(images[0]).hexdigest(),rear_sha256=sha256(images[1]).hexdigest(),
                                    ending_3pair_state=kind))
                used=set()
                for cohort,kind,i in split(name,seq,state,pairs):
                    ids=range(i,i+21)
                    if used.intersection(ids):
                        raise ValueError('cohort overlaps')
                    used.update(ids)
                    segment=pairs[i:i+21]
                    base=dict(run=name,cohort=cohort,state=kind,first=int(seq[i]),last=int(seq[i+20]))
                    windows.append(dict(**base,continuous=int(all(usable(segment)[1:]))))
                    results.extend(inject(base,segment,data[i:i+21]))
                    cyclic=list(workers.map(live_cycle,enumerate(segment)))
                    controls.extend(observed(name,segment,cyclic,'liveQ3_'+cohort+'_'+str(seq[i])))
                print(name, len(used)//21, 'windows',flush=True)
    for name,rows in [('内容索引',index),('未冻结对照',controls),('分组',windows),('注入逐窗',results)]:
        emit(out,name,rows)
    stats = dict(mjpg_pin=MJPG,db_pin=DB,metadata={k:SETS[k] for k in MJPG},opencv=cv2.__version__,
                 numpy=np.__version__,python=sys.version.split()[0],rules=RULES,cycles=MODES,pairs=len(index),
                 windows=len(windows),injections=len(results)//len(RULES))
    (out/'核对.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
