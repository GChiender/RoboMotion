"""Indexed extraction of paired raw neighborhoods. No interpolation or timestamp substitution."""
import csv
import gzip
from hashlib import sha256
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from s2r_transfer.sessions import decode, sha, require, URDF, SHA
from s2r_unified.periodic_input import TOPICS, source
from .clock import CADENCE, MS, duplicates

SOURCE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_unified/periodic/正式'
PINS = {
    '事件':'cc57931484f8bbec934c303cfde858aea6eec7a27d4cc67c85b77c13cb04d2db',
    '各段':'0cead0ea53a96724d8b0f155ed012e2cf9d000523e9f778ad77b7cc34876fc8b',
    '来源':'07c7c3029737859ab08263f29cb319c68b04478b15d43d1cc1a55820f984d50a'
}


def read(name):
    path = SOURCE/(name+'.csv')
    require(sha(path)==PINS[name],name)
    with path.open(encoding='utf-8-sig') as f:
        return [{k:(int(v) if v.isdigit() and name!='来源' else v) for k,v in r.items()}
                for r in csv.DictReader(f)]


def archive():
    require(sha(URDF)==SHA,'original model')
    dirs = {}
    for origin in read('来源'):
        label = origin['session']
        jobs, spans, pins = source(label)
        root = sha256()
        for _, i, path in jobs:
            root.update(f'{i:06d}.jsonl.gz {sha(path)}\n'.encode())
        pins.update(count=str(len(jobs)), raw=root.hexdigest())
        require(pins == origin, 'raw digest '+label)
        dirs[label] = jobs[0][2].parent
    return dirs


@lru_cache(maxsize=2)
def lines(root, shard):
    return gzip.decompress((root/f'{shard:06d}.jsonl.gz').read_bytes()).split(b'\n')


def samples(root, event, start, end):
    lane = event['channel']
    pivot = event['line']-1
    shard = event['shard']
    left = right = lines(root,shard)
    before = left[max(pivot-900,0):pivot]
    after = right[pivot:pivot+900]
    if len(before)<900 and shard>1:
        before = lines(root,shard-1)[-900:]+before
    if len(after)<900 and (root/f'{shard+1:06d}.jsonl.gz').exists():
        after = after + lines(root,shard+1)[:900]
    def unpack(block):
        for raw in block:
            if not raw:
                continue
            _, host, key, data = raw.split(b',',3)
            if TOPICS.get(key)!=lane or not start<=int(host)<end:
                continue
            b = bytes.fromhex(data[1:-2].decode())
            t, _ = decode(lane,b)
            if lane == 'imu':
                payload = b[34:58]+b[67:91]+b[100:132]
            else:
                # Only q, dq, effort for feedback; all 6 command columns except heart.
                payload = b[298:298+(384 if lane=='state' else 768)]
            yield t, int(host), payload
    prior = list(unpack(before))
    post = list(unpack(after))
    require(prior[-1][:2]==(event['previous_board'],event['previous_host']) and
            post[0][:2]==(event['board'],event['host']), 'source edge')
    require(len(prior)>=100 and len(post)>=40,'neighborhood incomplete')
    return prior[-100:]+post[:40]


def measure(job):
    root, event, span, error = job
    records = samples(root, event, span['start'], span['end'])
    board, host, payload = zip(*records)
    lane = event['channel']
    dt = CADENCE[lane]
    k = 100//dt
    # Previous package is index 99. A warning is requested k samples before its prediction.
    warn = 99-k-error if error is not None else None
    require(warn is None or 0<=warn<99, 'alert unobservable')
    # Fixed 40 ms to either side excluding the gap itself, no censoring of repeated values.
    n = 40//dt
    return dict(span=event['span'],channel=lane,order=event['order'],shard=event['shard'],
        line=event['line'],before_ns=board[99],after_ns=board[100],width_ns=board[100]-board[99],
        pre_post_pairs=n,duplicates_pre=duplicates(payload[99-n:100]),equal_across=int(payload[99]==payload[100]),
        duplicates_post=duplicates(payload[100:101+n]),first_repeat=int(payload[100]==payload[101]),
        span_after_ns=board[100+n]-board[99],span_before_ns=board[99]-board[98-n],
        nominal_ns=(n+1)*dt*MS,
        phase_ns=(board[100+n]-board[99])-(board[99]-board[98-n]),
        duplicate_dt_ns=board[101]-board[100],next_dt_ns=board[102]-board[101],
        post32_shift_ns=(board[132]-board[99])-(board[99]-board[66]),
        count_error=error,warning_at_ordinal=(event['ordinal']-1-k-error if warn is not None else None),
        warning_board=(board[warn] if warn is not None else None),warning_host=(host[warn] if warn is not None else None),
        board_lead_ns=(board[99]-board[warn] if warn is not None else None),
        host_lead_ns=(host[99]-host[warn] if warn is not None else None))


def neighborhoods(events, spans, errors):
    dirs = archive()
    index = {(r['span'],r['lane']):r for r in spans}
    jobs = [(dirs[e['span'][0]],e,index[e['span'],e['channel']],errors.get((e['span'],e['channel'],e['order']))) for e in events]
    with Pool(3) as pool:
        return pool.map(measure, jobs, chunksize=2)


def receive(events,raw,residuals,models):
    """Match host-only delays between the previous observation and the sample-based warning."""
    from .clock import prewarning
    from collections import defaultdict
    path = SOURCE/'收包间隔.csv'
    require(sha(path)=='907e4ca2045933dbf6c8a35d2ce3cd5d74061af713d554fcd28e8a1948c540d2','rx')
    rx=defaultdict(list)
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rx[r['span'],r['channel']].append({k:int(r[k]) for k in
                ('ordinal','board_gap','host_gap','shard','line','host')})
    by_event={(e['span'],e['channel'],e['order']):e for e in events}
    by_raw={(e['span'],e['channel'],e['order']):e for e in raw}
    out=[]
    for item in residuals:
        s,k,n=item['span'],item['channel'],item['order']
        a=by_event[s,k,item['anchor_order']]
        e=by_event[s,k,n]
        p=by_raw[s,k,n]
        due=prewarning(models[k],k,a,p,e)
        require(due==item['predicted_ordinal'],'forecast mismatch')
        candidates=[r for r in rx[s,k] if a['ordinal']<r['ordinal']<=p['warning_at_ordinal']]
        peak=max(candidates,key=lambda r:r['host_gap'],default={})
        offset=lambda h,t:(h-a['previous_host'])-(t-a['previous_board'])
        out.append(dict(span=s,channel=k,order=n,anchor_order=item['anchor_order'],
            prediction=due,warning_at=p['warning_at_ordinal'],warning_host=p['warning_host'],
            host_lead_ns=p['host_lead_ns'],board_lead_ns=p['board_lead_ns'],
            over20_before_warning=len(candidates),peak_shard=peak.get('shard'),peak_line=peak.get('line'),
            peak_host=peak.get('host'),peak_host_gap_ns=peak.get('host_gap'),same_board_gap_ns=peak.get('board_gap'),
            warning_clock_change_ns=offset(p['warning_host'],p['warning_board']),
            at_gap_clock_change_ns=offset(e['previous_host'],e['previous_board'])))
    return out
