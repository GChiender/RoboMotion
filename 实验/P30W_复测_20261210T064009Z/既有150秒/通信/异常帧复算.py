"""在本地复算完整的 candump 分段。无设备连接，时间取自板端 candump。"""
import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

base = Path(__file__).resolve().parent
files = sorted((base.parents[2] / 'P30W_can3_相机_20261210T055907Z/采集_20261209_223702/can').glob('can-*.log.gz'))
if not files:
    raise SystemExit('未发现已完成分段')
normal = ['000', '400', '001', '002', '003', '004', '005', '006', '407', '408']
expected = {i: 64 if i in ('000','400') else 12 for i in normal}
states = {'08': 'TX_WARNING', '20': 'TX_PASSIVE', '40': 'ACTIVE'}
payloads = {i: bytearray(b'\n') for i in normal}
times = defaultdict(list)
stats = defaultdict(Counter)
states_by_bus = {'can2': Counter(), 'can3': Counter()}
bus_times = defaultdict(list)
events, notices, ntimes, cycle, samples = [], [], [], [], []
patterns, missing_total = Counter(), Counter()
last, ncycles = None, 0

def finish(next_t):
    global ncycles
    if not cycle or cycle[0][1] != '400':
        return
    ncycles += 1
    count = Counter(row[1] for row in cycle)
    missing = [i for i in normal if not count[i]]
    repeated = {i: count[i] for i in normal if count[i]>1}
    missing_total.update(missing)
    odd = [e for e in cycle if e[3] is not None]
    patterns[(bool(odd), ','.join(missing) or '-', ','.join(sorted(repeated)) or '-')] += 1
    for t, i, data, event in odd:
        event.update(cycle_us=next_t-cycle[0][0], missing=missing, repeated=repeated,
                     sequence=[(a-t, b, c[:24]) for a,b,c,_ in cycle])

for seg, file in enumerate(files, 1):
    with gzip.open(file,'rt',encoding='ascii') as f:
        for lineno,row in enumerate(f,1):
            stamp, bus, content = row.split()
            i, _, data = content.partition('#')
            fd = data.startswith('#')
            flag = data[1] if fd else '-'
            if fd:
                data = data[2:]
            size = len(data)//2
            stats[bus][(i,size,flag)] += 1
            if i=='20000004':
                states_by_bus[bus][states.get(data[2:4],data[2:4])] += 1
            if expected.get(i)==size and flag=='1':
                bus_times[bus+'_'+i].append(int(stamp[1:-1].replace('.','')))
            if bus != 'can3':
                continue
            t = int(stamp[1:-1].replace('.',''))
            event = None
            if i == '20000004':
                ntimes.append(t)
                notices.append((states.get(data[2:4],data[2:4]),data))
            elif expected.get(i) != size or flag != '1':
                event = dict(file=file.name, line=lineno, timestamp=stamp[1:-1], t_us=t,
                             id=i, length=size, fd_flag=flag, payload=data,
                             preceding=[t-last[0],*last[1:]] if last else None)
                events.append(event)
            else:
                payloads[i].extend(data.encode()+b'\n')
                times[i].append(t)
            if i == '400':
                finish(t)
                cycle.clear()
            cycle.append((t,i,data,event))
            last = (t,i,data[:24])

for event in events:
    t = event['t_us']
    j = bisect_right(ntimes,t)
    for key,k in [('prev_state',j-1),('next_state',j)]:
        if 0<=k<len(ntimes):
            event[key] = [ntimes[k]-t,*notices[k]]
    data = event['payload']
    prefix = data[:24]
    event['zero_tail_bytes'] = (len(data)-24)//2 if len(data)>24 and not data[24:].strip('0') else 0
    event['prefix_bytes'] = len(prefix)//2
    event['prefix_counts'] = {i: buf.count(b'\n'+prefix.encode()) for i,buf in payloads.items()} if prefix else {}
    event['neighbors_us'] = {}
    for i, ts in times.items():
        j = bisect_left(ts,t)
        if 0<j<len(ts):
            event['neighbors_us'][i] = [ts[j-1]-t, ts[j]-t, ts[j]-ts[j-1]]

# 阈值 3 ms 仅用于标出超过约 1.5 周期的间隔。它不足以证明物理丢包。
gap_counts = {}
for i in ('407','408'):
    ts = times[i]
    covered = {e['t_us'] + e['neighbors_us'][i][1] for e in events if i in e.get('missing',[]) and i in e['neighbors_us']}
    gaps = [(a,b,b-a,b in covered) for a,b in zip(ts,ts[1:]) if b-a>3000]
    gap_counts[i] = dict(total=len(gaps),with_odd=sum(x[-1] for x in gaps),max_us=max((x[2] for x in gaps),default=0),details=gaps)
long_gaps = {}
for channel, ts in sorted(bus_times.items()):
    gaps = [(a,b,b-a) for a,b in zip(ts,ts[1:]) if b-a>3000]
    long_gaps[channel] = {'count':len(gaps),'max_interval_us':max(b-a for a,b in zip(ts,ts[1:])), 'gaps_over_3000us':gaps}
report = dict(states_by_bus=states_by_bus,long_gaps=long_gaps,wheel_gaps_over_3000us=gap_counts,files=[x.name for x in files], complete_cycles=ncycles, missing_cycles=dict(missing_total),
    cycles_by_anomaly_missing_repeated=[[*k,v] for k,v in patterns.most_common()],
    frame_counts={b:[[*k,v] for k,v in sorted(cnt.items())] for b,cnt in stats.items()},events=events)
(base/'异常帧明细.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
summary = [
    f'已关闭分段 {len(files)} 个，can3 完整 0x400 周期 {ncycles} 个，异常数据帧 {len(events)} 条。',
    '以相邻 0x400 为周期边界，跨分段连续统计，剔除首尾不完整周期。正常帧要求 FD 标志 1，000 和 400 长 64 字节，001–006、407、408 长 12 字节。20000004 单列为控制器通知。',
    '各列依次为分段/行号、板端秒、异常 ID、长度、同周期缺少的 ID、同总线正常帧前缀匹配次数、前后 407/408 的间隔（µs）、前后控制器状态和相对时间（µs）。前缀最长取 12 字节。']
for e in events:
    matches = ','.join(f'{i}×{n}' for i,n in e['prefix_counts'].items() if n)
    gaps = '/'.join(str(e['neighbors_us'].get(i,['-'])[-1]) for i in ('407','408'))
    states_text = ' '.join(f'{e[k][1]}({e[k][0]:+d})' if k in e else '未知' for k in ('prev_state','next_state'))
    summary.append(f"{e['file']}/{e['line']} {e['timestamp']} {e['id']} {'FD' if e['fd_flag']!='-' else 'CAN'}{e['length']} {','.join(e.get('missing',['边界'])) or '-'} {matches or '-'} {gaps} {states_text}")
summary.append('空载荷无匹配依据。下列为相邻正常轮帧的间隔统计，3 ms 为筛查门槛，间隔过长也可能来自调度抖动。')
for i,g in gap_counts.items():
    summary.append(f"{i} 超过 3 ms 的间隔共 {g['total']} 次，其中 {g['with_odd']} 次包含对应缺口的异常帧。最大间隔 {g['max_us']} µs。")
summary.extend(['无异常 ID 也可能发生跨周期到达。下列各行依次为是否含异常帧、缺少 ID、重复 ID、周期数。', *[f'{int(a)} {b} {c} {v}' for (a,b,c),v in patterns.most_common()],
    '前缀、缺口和状态的共同出现只提供关联证据。短前缀不含完整节点号。记录点是主板 SocketCAN，无法用此数据区分物理线束、收发器、控制器、驱动或采集环节，也不能认定电机硬件故障或将异常载荷直接填回训练集。'])
summary.append('各总线状态通知与各 ID 超过 3 ms 的间隔数、最大间隔 µs')
summary.extend([f'{b} {sum(count.values())} {dict(count)}' for b,count in states_by_bus.items()])
summary.extend([f"{channel} {values['count']} {values['max_interval_us']}" for channel,values in long_gaps.items()])
(base/'异常帧核验.txt').write_text('\n'.join(summary)+'\n')
print('\n'.join(summary[:28]))
