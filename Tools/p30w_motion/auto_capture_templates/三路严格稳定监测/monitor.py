#!/usr/bin/python3
"""Follow complete raw JSONL rows, including from the active gzip segment."""
from collections import Counter, deque
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

OUT = Path(__file__).resolve().parent
S = OUT.parent
sys.path.insert(0, str(next(p for p in S.parents if (p/'Tools/p30w_motion').is_dir())/'Tools/p30w_motion'))
from prepare import NAMES, STATE, TARGET, TOPICS, TYPES

NS = 1_000_000_000
MS = 1_000_000
LIMITS = dict(imu=10, state=4, target=4)
NAMES = set(NAMES)
SESSION = json.loads((S/'session.json').read_text())
assert SESSION['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert SESSION['device'] == 'P30W-C0-HW0D3' and SESSION['source_kind'] == 'real'
seen = {k: None for k in LIMITS}
first = {}
longest = 0.
last_status = 0.
breaks = deque()
samples = {k:deque() for k in LIMITS}
spans = deque()
imu_previous = None
imu_unchanged_since = 0
last_global = None
last_event = 0
read_errors = 0
ready_since = None
first_pass = next(OUT.glob("通过_*.json"),None)

def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines(keepends=True) if l.endswith(b'\n')]

def save(name, data):
    tmp = OUT/(name+'.stage')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(OUT/name)

def duration():
    if len(first) != 3: return 0.
    return max(0,min(min(seen[k][a] for k in LIMITS)-max(first[k][a] for k in LIMITS) for a in (0,1)))/NS

def invalidate():
    global longest, ready_since
    d = duration()
    if d: spans.append((max(x[1] for x in seen.values() if x),d))
    longest=max(longest,d)
    first.clear()
    ready_since=None

def decode(kind,topic,wire):
    buf = io.BytesIO(bytes.fromhex(wire))
    m=TYPES[topic].decode(buf)
    valid=not buf.read(1) and m.schema_version==m.SCHEMA_VERSION and m.send_time_ns>0
    sig=None
    if kind=='imu':
        objects=(m.acceleration,m.angular_velocity,m.quaternion)
        valid &= all(o.send_time_ns==m.send_time_ns for o in objects)
        values=tuple(getattr(o,f) for o,fields in zip(objects,('xyz','xyz','xyzw')) for f in fields)
        valid &= all(map(math.isfinite,values))
        sig=values[:6]
    else:
        fields = STATE if kind=='state' else TARGET
        valid &= m.joint_num==16 and len(m.joint_name)==16 and set(m.joint_name)==NAMES
        vals = np.asarray([getattr(m,f) for f in fields],dtype=np.float64)
        valid &= vals.shape==(len(fields),16) and np.isfinite(vals).all()
        if kind=='state': valid &= all(e==0 for e in m.err_num) and all(n==4096 for n in m.state_num)
    return m.send_time_ns, bool(valid), sig

def handle_row(row, number, line_no):
    global imu_previous, imu_unchanged_since,last_global,read_errors
    wall,h,topic,wire=json.loads(row)
    k=TOPICS.get(topic)
    if k not in LIMITS:return
    if last_global is not None and h<last_global:raise RuntimeError('Raw global host time regressed')
    last_global=h
    board,valid,sig=decode(k,topic,wire)
    if k=='imu':
        if sig!=imu_previous or imu_unchanged_since==0:
            imu_previous=sig;imu_unchanged_since=board
        if board-imu_unchanged_since>=100*MS:valid=False
    prev=seen[k]
    dh=db=0
    if prev:
        db,dh=board-prev[0],h-prev[1]
    reasons=[]
    if prev and not 0<db<=LIMITS[k]*MS:reasons.append('board_gap')
    if prev and not 0<=dh<=20*MS:reasons.append('host_gap')
    if not valid:reasons.append('invalid_or_frozen')
    if reasons:
        invalidate()
        breaks.append(dict(topic=k,reasons=reasons,board_ns=board,host_ns=h,board_ms=db/MS,host_ms=dh/MS,shard=number,line=line_no))
    rec=(board,h,wall,number,line_no)
    seen[k]=rec
    if valid:first.setdefault(k,rec)
    samples[k].append((board,h,db,dh,number,line_no))

def capture_state():
    c=json.loads((S/'capture.json').read_text());now=time.monotonic_ns()
    healthy=c['ready'] and c['transport_up'] and c['state']=='recording' and 0<=now-c['updated_mono_ns']<2*NS
    healthy=healthy and all(0<=now-c['last_seen_mono_ns'].get(t,0)<2*NS for t,k in TOPICS.items() if k in LIMITS)
    return c,healthy

def events():
    return max([0]+[e['host_mono_ns'] for p in [S/'events.jsonl',S/'tunnel.jsonl'] for e in lines(p)
        if e['event'] in ('capture_start','ssh_up','ssh_down','transport_up','transport_down')
        or (TOPICS.get(e.get('topic')) in LIMITS and e['event'] in ('queue_loss','topic_silent','topic_resumed'))])

def camera_state(now):
    coverage={}
    d=S/'同步影像'
    for n in ('video0','video2'):
        files=sorted((d/n).glob('[0-9]*.jsonl'))
        if not files:return None
        tail=lines(files[-1])
        if not tail:return None
        r=tail[-1]
        if not (0<=now-r['host_rx_mono_ns']<2*NS and r['jpeg_markers'] and r['board_unix_ns']):return None
        coverage[n]={'sequence':r['sequence'],'source_id':files[-1].name,'age_s':(now-r['host_rx_mono_ns'])/NS}
    match=json.loads((d/'时间对齐/实时核对.json').read_text())
    if not 0<=time.time_ns()-match['checked_host_unix_ns']<35*NS:return None
    for n in ('video0','video2'):
        if match['cameras'].get(n,{}).get('counts',{}).get('matched',0)<1:return None
        coverage[n]['indexed']=match['cameras'][n]['indexed']
    return coverage

def assess(number,line_no):
    global last_event,ready_since,last_status,first_pass
    now=time.monotonic_ns()
    event=events()
    # Journals can produce an outage before samples resume. The next sample in each
    # stream must start beyond the most recent transport/gap event.
    if event>last_event:
        last_event=event
        if any(x[1]<event for x in first.values()):
            invalidate()
    if any(v is None for v in seen.values()):return False
    htail=min(x[1] for x in seen.values())
    cutoff=htail-180*NS
    for q in samples.values():
        while q and q[0][1]<cutoff:q.popleft()
    while breaks and breaks[0]['host_ns']<cutoff:breaks.popleft()
    while spans and spans[0][0]<cutoff:spans.popleft()
    c,alive=capture_state()
    d=duration()
    lag=(now-htail)/NS
    upper=max([d]+[min(duration_s, max(0,(end-cutoff)/NS)) for end,duration_s in spans])
    result=dict(session_id=SESSION['capture_id'],checked_unix_ns=time.time_ns(),source_shard=number,line=line_no,raw_lag_s=round(lag,3),
                ready=c['ready'],window_s=round(d,4),longest_recent_180_s=round(upper,4),longest_since_monitor_s=round(max(longest,d),4),
                recent_faults=dict(Counter(b['topic']+'/'+','.join(b['reasons']) for b in breaks)),last_faults=list(breaks)[-5:])
    fresh = alive and 0<=lag<1.5
    result.update(capture_alive=bool(alive),telemetry_fresh=bool(fresh),
                  ready_60s=False,first_pass=None if first_pass is None else first_pass.name)
    now_seconds=time.monotonic()
    if now_seconds-last_status<0.8:return False
    last_status=now_seconds
    if d<60 or not fresh:
        ready_since=None
        save('当前状态.json', result)
        return False
    if ready_since is None:
        ready_since=htail
    if htail-ready_since<0.2*NS:
        save('当前状态.json', result)
        return False
    cameras=camera_state(now)
    if cameras is None or event>max(x[1] for x in first.values()):
        save('当前状态.json', result)
        return False
    result.update(cameras=cameras,ready_60s=True)
    if first_pass is not None:
        save('当前状态.json', result)
        return False
    stats={}
    for k,q in samples.items():
        min_b=min(x[0] for x in seen.values())-60*NS
        min_h=htail-60*NS
        rows=list(q)
        # Include samples individually bracketing last 60 s on each clock.
        i=min(np.searchsorted([x[0] for x in rows],min_b,'right')-1,np.searchsorted([x[1] for x in rows],min_h,'right')-1)
        j=max(np.searchsorted([x[0] for x in rows],min_b+60*NS,'left'),np.searchsorted([x[1] for x in rows],htail,'left'))
        if i<0 or j>=len(rows):return False
        sl=rows[i:j+1]
        if sl[0][1]<first[k][1] or sl[0][0]<first[k][0]:return False
        dt=np.diff([a[0] for a in sl]);dh=np.diff([a[1] for a in sl])
        if dt.max()>LIMITS[k]*MS or dt.min()<=0 or dh.max()>20*MS or dh.min()<0:return False
        stats[k]=dict(frames_bracketing=len(sl),hz=(len(sl)-1)*NS/(sl[-1][0]-sl[0][0]),
            max_board_ms=dt.max()/MS,max_host_ms=dh.max()/MS,
            first_board_ns=sl[0][0],last_board_ns=sl[-1][0],first_host_ns=sl[0][1],last_host_ns=sl[-1][1],
            first_source=[int(sl[0][4]),int(sl[0][5])],last_source=[int(sl[-1][4]),int(sl[-1][5])])
    again,live=capture_state()
    if not live or events()!=event:return False
    result.update(ok=True,stats=stats,cameras=cameras,limits_ms=dict(host=20,**LIMITS),host_boot_id=SESSION['boot_id'])
    out='通过_'+str(result['checked_unix_ns'])+'.json'
    save(out,result)
    first_pass=OUT/out
    result["first_pass"]=out
    save("当前状态.json",result)
    print(str(first_pass),flush=True)
    return False

def main():
    initial=sorted((S/'raw').glob('*.gz'))
    number=max(1,int(initial[-1].name[:6])-8) if initial else 1
    while True:
        close=S/'raw'/f'{number:06d}.jsonl.gz'
        part=close.with_suffix('.gz.partial')
        if not close.exists() and not part.exists():
            time.sleep(.12);continue
        try:f=(close if close.exists() else part).open('rb')
        except FileNotFoundError:continue
        with f:
            decoder=zlib.decompressobj(16+zlib.MAX_WBITS)
            pending=b'';count=0
            while True:
                block=f.read(256*1024)
                if block:
                    decompressed=decoder.decompress(block)
                    batch=(pending+decompressed).split(b'\n')
                    pending=batch.pop()
                    for row in batch:
                        count+=1;handle_row(row,number,count)
                if decoder.eof:
                    if pending or decoder.unused_data:raise RuntimeError('unexpected raw gzip boundary')
                    if assess(number,count):return
                    break
                if not block:
                    if close.exists():
                        # Writer could rename between an EOF read and this stat.
                        if f.tell()<close.stat().st_size:continue
                        raise RuntimeError('closed shard without gzip CRC')
                    if assess(number,count):return
                    if capture_state()[0]['state']!='recording':return
                    time.sleep(.15)
        number+=1

if __name__=='__main__':main()
