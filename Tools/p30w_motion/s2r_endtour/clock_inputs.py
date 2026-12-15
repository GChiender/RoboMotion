"""Independent reconstruction from archived B/D clocks. Never request image data from a device."""
from hashlib import sha256
import gzip, json, struct
from .clock_core import (require,pin,read,sha,digest,load,LAB,D,B,MS,HERE,OLD,NEW,SUITES,PLAN,
                         CURRENT,PREVIOUS,WARM,PERIOD,OLD_INPUT,CAPTURE)

MANIFEST='aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c'
MODEL='619ecdb92021c8b84277c5a13947f0ae43faf6515c73c2dd08fe69e1e024dc85'
GPU='c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616'
SPLIT='50a2054771ad3f38a2503ac442f96ced9cff9e5aa1af4003aeb28e8ca928783e'
FRONT='aa20692741f73e347e413519e1a3a181d2cf65eba209f00f64f38028b64cfdaa'
BOLD=LAB/'P30W_运动采集'/B
DOLD=LAB/'P30W_运动采集'/D
SOURCE=LAB/'P30W_动作整理'/D/'原始文件.sha256'
LABELS=LAB/'P30W_仿真训练'/D/'视觉/本台图像时序01/gpu.jsonl'
LINK=SUITES/'task_p30w_s2r_split/link/正式/D双摄.csv'
TOPICS=('latentos/imu','latentos/joint_state','latentos/joint_command_mit')

def models():
    v=LAB/'P30W双RGB_20261211'
    files={}
    for base,doc,key in [('v10','verified.json','sha256'),('v9','raw.json','source')]:
        f=v/base/doc
        if base=='v10':pin(f,MODEL)
        else:require(str(f.relative_to(v)) in files,'linked prior')
        for rel,h in load(f)[key].items():
            test=(v/base/rel).resolve()
            require(test.is_relative_to(v),'local model')
            files[str(test.relative_to(v))]=sha(pin(test,h))
    for f,h in [(v/'v7/B.pt','c270724618adb0e7e9a2c591933eec502226f19f6a7e71b3740a301f4a87c8c5'),
       (LAB.parent/'Tools/industrial_patrol/weights/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth',
        '73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e')]:
        files[f.name]=sha(pin(f,h))
    return dict(files=len(files),sha256=digest(files))

def channels(spec):
    import numpy as np
    f='events.jsonl'
    stamps=[x['host_mono_ns'] for x in map(json.loads,pin(DOLD/f,spec['./'+f]).read_bytes().splitlines())
              if x['event']=='transport_up']
    require(len(stamps)==1,'D boot')
    shards=sorted((DOLD/'raw').glob('*.jsonl.gz'))
    require(len(shards)==27,'D shard count')
    signals={name:[] for name in TOPICS}
    for file in shards:
        with gzip.open(pin(file,spec['./raw/'+file.name])) as fd:
            for line in fd:
                _,host,kind,payload=json.loads(line)
                if host<stamps[0] or kind not in signals:continue
                require(payload.startswith('4c4f4344'),'D message')
                board=struct.unpack('<q',bytes.fromhex(payload[34:50]))[0]
                signals[kind].append((board,host))
    arrays=[]
    for pts in signals.values():
        board,host=np.array(pts,dtype=np.int64).T
        require(np.all(board[1:]>board[:-1]) and np.all(host[1:]>=host[:-1]),'D clocks')
        arrays.append((board,host,host-board))
    loc='定向遥测实录/接收边沿.bin'
    values=np.fromfile(pin(DOLD/loc,spec['./'+loc]),dtype='u1,<i8,<i8,<i8,<i8,<i8,<i8')
    q,h=values['f3'].copy(),values['f6'].copy()
    require(len(values)==457691 and np.all(q[1:]>q[:-1]) and np.all(h[1:]>h[:-1]),'D UDP')
    return arrays,q,h

def anchor(streams,t,receipt):
    shifts=[]
    for board,host,offset in streams:
        left=board.searchsorted(t-2_000*MS)
        right=min(board.searchsorted(t,side='right'),host.searchsorted(receipt,side='right'))
        require(left<right,'no supporting observation')
        shifts.append(int(offset[left:right].min()))
    return t+min(shifts)

def floor_time(q,h,dq,receipt):
    if dq<q[0] or dq>q[-1]:return None
    i=q.searchsorted(dq-2_000*MS)
    j=h.searchsorted(receipt,side='right')
    if i>=j:return None
    # The board-to-host monotonic clock ratio bound is 101/100.
    return max(0,int(((receipt-h[i:j])*100//101 + q[i:j]-dq).max()))

def video(spec,camera):
    frames=[]
    for index in range(1,10):
        stem=f'同步影像/{camera}/{index:07d}'
        meta=pin(DOLD/(stem+'.jsonl'),spec['./'+stem+'.jsonl'])
        movie=pin(DOLD/(stem+'.mjpg'),spec['./'+stem+'.mjpg'])
        with movie.open('rb') as block:
            for line in meta.read_bytes().splitlines():
                r=json.loads(line)
                require(r['sequence']==len(frames) and r['epoch']==1 and r['v4l2_flags']==73729 and r['offset_bytes']==block.tell()
                    and r['board_unix_ns']==r['v4l2_mono_ns']+r['clock_offset_ns'],'D JPEG reference')
                data=block.read(r['length_bytes'])
                require(len(data)==r['length_bytes'] and data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'),'D JPEG markers')
                frames.append((r,sha256(data).hexdigest()))
            require(not block.read(1),'unaccounted bytes')
    require(len(frames)==PERIOD,'D JPEG total')
    return frames

def exposure_data():
    spec={file:h for h,file in (s.split('  ',1) for s in pin(SOURCE,MANIFEST).read_text().splitlines())}
    raw=pin(BOLD/'同步影像/video2/0000001.jsonl',FRONT)
    b=[(r['v4l2_mono_ns'],r['board_dequeue_mono_ns']) for r in map(json.loads,raw.read_bytes().splitlines()[6:])]
    require(len(b)==858 and all(x[0]<x[1] and x[0]<y[0] for x,y in zip(b,b[1:])),'B timestamps')
    streams,q,h=channels(spec)
    links=read(pin(LINK,SPLIT))
    labels=[json.loads(x) for x in pin(LABELS,GPU).read_bytes().splitlines()]
    rear,front=video(spec,'video0'),video(spec,'video2')
    d=[]
    for n,(ref,lab,left,right) in enumerate(zip(links,labels,front,rear,strict=True)):
        require(n==int(ref['seq'])==lab['seq'] and left[0]['boot_id']==right[0]['boot_id'],'D paired frame')
        pair=[]
        for side,frame,lens,id_ in [('front',left,1,'video2'),('rear',right,0,'video0')]:
            r,jpeg=frame
            view=lab['views'][lens]
            require(view['camera']==id_ and view['sha256']==jpeg,'D JPEG chronology')
            v,dq,rx,board=[r[k] for k in ('v4l2_mono_ns','board_dequeue_mono_ns','host_rx_mono_ns','board_unix_ns')]
            stamp=min(rx-(dq-v),anchor(streams,board,rx))
            bound=floor_time(q,h,dq,rx)
            for k,num in dict(v=v,dq=dq,rx=rx,stamp=stamp,lb=bound,bytes=r['length_bytes']).items():
                require(ref[f'{side}_{k}']==('' if num is None else str(num)),f'D {n} {side} {k}')
            pair.append((v,dq,rx,stamp,bound,r['clock_uncertainty_ns']))
        f,r=pair
        origin=min(f[3],r[3])-f[0]
        txf,txr=[k[2]-origin-k[1] for k in pair]
        legacy=max(f[2],r[2])-origin-max(f[1],r[1])
        margin=max(f[-1],r[-1])
        require((txf,txr,legacy,margin)==tuple(int(ref[k]) for k in ('front_tx','rear_tx','legacy_pair_tx','margin')),
                'transfer reconstruction')
        require(f[0]<r[0] and min(txf,txr,legacy)>0,'transfer sign')
        d.append((r[0]-f[0],txf,txr,f[4],r[4],margin,legacy))
    return b,d[7:],labels,dict(topics={s:len(item[0]) for s,item in zip(TOPICS,streams)},udp=len(q),d_frames=len(d)*2,
               b_intervals=len(b)-1,lower_bounds=sum(int(v[3] is not None)+int(v[4] is not None) for v in d))

def arrived(qf,qr,txf,txr,lbf,lbr,due):
    require(all(type(x) is int and x>=0 for x in (txf,txr,lbf if lbf is not None else 0,lbr if lbr is not None else 0)),'TX')
    f=qf+max(txf,lbf or 0)
    r=qr+max(txr,lbr or 0)
    # Apply the legacy minimum pair delay without changing the order of the cameras.
    return (f,r) if max(f,r)>=due else (f+due-max(f,r),r+due-max(f,r))

def stream(b,exposures,end):
    k=0
    start=-exposures[0][0]
    rows=[]
    while k<=2*CURRENT:
        phase=k%len(exposures)
        dt,txf,txr,lbf,lbr,margin,legacy=exposures[phase]
        lap,pos=divmod(2*k,len(b)-1)
        f=start+b[pos][0]-b[0][0]+lap*(b[-1][0]-b[0][0])
        r=f+dt
        qf=f+b[pos][1]-b[pos][0]
        qr=r+b[pos+1][1]-b[pos+1][0]
        dq=max(qf,qr)
        rx=dq+legacy
        sf,sr=arrived(qf,qr,txf,txr,lbf,lbr,rx)
        require(f<r<dq<rx and (not rows or (r>rows[-1]['rear_ns'] and f>rows[-1]['front_ns'])),'exposure chronology')
        rows.append(dict(seq=7+k,transfer_seq=7+phase,b_seq=7+pos,front_ns=f,rear_ns=r,dq_ns=dq,margin_ns=margin,
             rx_ns=rx,front_rx_ns=sf,rear_rx_ns=sr,measure_seq=(4465+WARM+k)%PERIOD))
        if r>end:return rows
        k+=1
    raise ValueError('source duration')

def inputs(rows):
    delta=rows[0]['rx_ns']
    warm=[dict(due=t,rear=t,front=t,jpeg=4465+n) for n,t in enumerate(j*10**9//15 for j in range(-WARM,0))]
    return warm+[dict(due=v['rx_ns']-delta,rear=v['rear_rx_ns']-delta,front=v['front_rx_ns']-delta,jpeg=v['measure_seq'])
                 for v in rows]

def validate(expected,rows):
    require(len(rows)==len(expected)>0,'input coverage')
    prior=None
    for pair,item in zip(expected,rows,strict=True):
        require(pair=={k:int(v) for k,v in item.items()},'input binding')
        require(pair['due']<=max(pair['rear'],pair['front']) and
          (prior is None or prior<min(pair['rear'],pair['front'])),'crossing jobs')
        prior=max(pair['rear'],pair['front'])
    return True

def sources():
    pin(HERE/'plan.md',PLAN)
    b,d,labels,totals=exposure_data()
    frames=stream(b,d,1_200_000*MS)
    require(len(frames)==CURRENT and frames[PREVIOUS-2]['rear_ns']<=900_000*MS<frames[PREVIOUS-1]['rear_ns'],'duration')
    schedule=inputs(frames)
    validate(schedule[:PREVIOUS+WARM],read(pin(OLD/'输入.csv',OLD_INPUT)))
    validate(schedule,read(pin(NEW/'输入.csv',CAPTURE)))
    return frames,labels,dict(**totals,models=models(),exposures=digest(frames),input=CAPTURE,prior=OLD_INPUT,
        plan=PLAN,manifest=MANIFEST,camera=GPU,windows=SPLIT,raw_front=FRONT,first_ns=frames[0]['front_ns'],
        last_ns=frames[-1]['rear_ns'],preheat=WARM,scored=CURRENT,elapsed_ns=schedule[-1]['due'])

if __name__=='__main__':print(json.dumps(sources()[-1],indent=2,ensure_ascii=False))
