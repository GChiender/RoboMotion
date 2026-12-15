"""只读分析 P30W 的 SocketCAN 文本记录，按采集窗口分开计算。"""
import bisect
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
RX = (1, 2, 3, 4, 5, 6, 0x407, 0x408)
ERR = 0x20000004
CTRL = {0x08: 'TX_WARNING', 0x20: 'TX_PASSIVE', 0x40: 'ACTIVE'}


def local(ns):
    sec, rem = divmod(ns, 10**9)
    dt = datetime.fromtimestamp(sec, timezone(timedelta(hours=8)))
    return dt.strftime('%Y-%m-%d %H:%M:%S') + f'.{rem:09d}+08:00'


def stats(values):
    if not values:
        return {'n': 0}
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values),
            'max': max(values)}


def inputs(filename):
    rows = defaultdict(list)
    net = []
    with gzip.open(filename, 'rt') as fp:
        for line_no, line in enumerate(fp, 1):
            if line.startswith('[{"ifindex"'):
                net.append({x['ifname']: x for x in json.loads(line)})
                continue
            if not line[0].isdigit() or ' can' not in line:
                continue
            t, b, direction, a, n, flags, drops, payload = line.split()
            data = bytes.fromhex(payload)
            assert len(data) == int(n)
            rows[b].append((int(t), direction, int(a, 16), data, int(flags), int(drops), line_no))
    return rows, net


def bus_summary(rows, net, bus):
    assert all(x[0] <= y[0] for x, y in zip(rows, rows[1:]))
    by_id, ctrl, other = defaultdict(list), [], Counter()
    for t, direction, i, p, flags, drop, line_no in rows:
        if direction != 'err':
            by_id[(direction, i)].append((t, p, flags, line_no))
        elif i == ERR:
            ctrl.append((t, p[1], p[6], p[7], line_no))
        else:
            other[hex(i)] += 1
    report = dict(first=local(rows[0][0]), last=local(rows[-1][0]), rows=len(rows),
                  socket_drop_count_max=max(r[5] for r in rows),
                  controller=Counter(CTRL.get(k, hex(k)) for _, k, *_ in ctrl),
                  error_frame_TEC=stats([v[2] for v in ctrl]), error_frame_REC=stats([v[3] for v in ctrl]),
                  other_error_frames=other, frames={})
    if len(net) >= 2:
        start, end = net[0][bus], net[-1][bus]
        a, b = (v['linkinfo']['info_xstats'] for v in (start, end))
        report['enclosing_snapshot_delta'] = {k: b[k] - a[k] for k in a}
        for direction in ('rx', 'tx'):
            a, b = (v['stats64'][direction] for v in (start, end))
            report['enclosing_snapshot_delta'][direction] = {k: b[k] - a[k] for k in a}
    for (direction, i), packets in sorted(by_id.items()):
        gaps = [(v[0] - u[0]) / 1e6 for u, v in zip(packets, packets[1:])]
        q = report['frames'][f'{direction} {hex(i)}'] = {
            'count': len(packets), 'gap_ms': stats(gaps),
            'gaps_above_3ms': sum(v > 3 for v in gaps),
            'lengths': Counter(len(p) for _, p, *_ in packets),
            'fd_flags': Counter(f for _, _, f, _ in packets)}
        if i <= 6:
            seq = [int.from_bytes(x[1][:2], 'little') for x in packets]
            q['first_two_bytes_le'] = dict(first=seq[0], last=seq[-1],
                not_incremented_by_one=sum((b-a) % 65536 != 1 for a,b in zip(seq,seq[1:])))
        if i in (0x407, 0x408):
            q['last_byte'] = Counter(p[-1] for _, p, *_ in packets)
    if bus != 'can3':
        return report
    t400 = [t for t, *_ in by_id['tx', 0x400]]
    t0 = [t for t, *_ in by_id['tx', 0]]
    # 两批 can3 都先回显 0x400，再回显 0x0。用两次 0x400 回显之间的中点划分控制器事件。
    assert len(t400) == len(t0) and all(a < b < c for a,b,c in zip(t400,t0,t400[1:]))
    boundaries = [(a+b)//2 for a,b in zip(t400,t400[1:])]
    events = defaultdict(list)
    phase = Counter()
    for t, kind, *_ in ctrl:
        j = bisect.bisect_right(boundaries, t)
        events[j].append(kind)
        if kind == 0x20:
            phase['before_400' if t < t400[j] else 'between_400_and_0' if t < t0[j] else 'after_0'] += 1
    report['tx_passive_phase'] = phase
    report['can3_tx_echo_delta_us'] = {key: stats([(b-a)/1e3 for j,(a,b) in enumerate(zip(t400,t0))
                if pred(events[j])]) for key,pred in (
                 ('tx_passive', lambda es: 0x20 in es), ('no_notification',lambda es: not es))}
    # 用 0x000 的低两字节检查 6 个腿部 ID 的序列完整性。轮反馈没有同样的递增字段。
    cmd = [p[:2] for _, p, *_ in by_id['tx',0]]
    assert len(cmd) == len(set(cmd))
    cmd2cycle = {seq: j for j,seq in enumerate(cmd)}
    absent = {}
    for i in RX:
        f = by_id['rx',i]
        if i <= 6:
            indexes = [cmd2cycle[p[:2]] for _,p,*_ in f]
        else:
            indexes = [bisect.bisect_right(t400,t)-1 for t,*_ in f]
        counts = Counter(indexes)
        absent[hex(i)] = {'missing_cycle_0_based': [j for j in range(len(cmd)) if not counts[j]],
                          'duplicate_cycles': [j for j,n in counts.items() if n > 1]}
    report['can3_reply_coverage'] = absent
    unusual = []
    for (direction, i), r in by_id.items():
        if direction != 'rx' or i in RX:
            continue
        for t,p,flags,line_no in r:
            j = bisect.bisect_right(t400,t) - 1
            tx_before = max((e[0] for e in ctrl if e[1] == 0x20 and e[0] <= t),default=None)
            neighbors = [v[0] for v in by_id['rx',0x408]]
            k = bisect.bisect_left(neighbors,t)
            unusual.append(dict(id=hex(i),time=local(t),line=line_no,cycle_0_based=j,
                   tx0_first_two_bytes_le=int.from_bytes(cmd[j],'little'), length=len(p),payload=p.hex(),
                   suffix_after_12_all_zero=not any(p[12:]),
                   exact_prefix_match_by_rx_id={hex(canid):sum(pp==p[:12] for _,pp,*_ in by_id['rx',canid]) for canid in RX},
                   elapsed_from_prev_tx_passive_us=(t-tx_before)/1e3 if tx_before else None,
                   enclosing_408_gap_ms=(neighbors[k]-neighbors[k-1])/1e6 if 0<k<len(neighbors) else None,
                   neighboring_frames=[dict(t_ns=q[0],direction=q[1],can_id=hex(q[2]),len=len(q[3]),raw_line=q[6])
                                    for q in rows if abs(q[0]-t) < 2500000]))
    report['unusual_rx'] = unusual
    return report


def inspect(name):
    rows, net = inputs(BASE/name)
    return dict(sha256=hashlib.sha256((BASE/name).read_bytes()).hexdigest(),
                **{bus:bus_summary(packets,net,bus) for bus,packets in rows.items()})


if __name__ == '__main__':
    results = {name:inspect(name) for name in ['can-raw.txt.gz','can-more.txt.gz']}
    (OUT/'can-summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n')
    for name,r in results.items():
        print(name, r['can2']['controller'],r['can3']['controller'],r['can3']['tx_passive_phase'])
        print('can3 echo Δ µs',r['can3']['can3_tx_echo_delta_us'])
        print('can3 gaps',r['can3']['can3_reply_coverage'])
        for a in r['can3']['unusual_rx']:
            print('unexpected', {k:v for k,v in a.items() if k != 'neighboring_frames'})
