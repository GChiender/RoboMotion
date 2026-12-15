"""Cross-subscriber byte, send-clock and receive-clock audit at D2775."""
import gzip
import hashlib
import json
from .link_source import D,TOPICS,require,np
from .link import pause,MS

def read(src,folder,begin,end):
    hits={}
    for i,l in enumerate(gzip.open(src.file(folder)),1):
        wall,t,topic,msg=json.loads(l)
        name=TOPICS.get(json.dumps(topic).encode())
        if name is None or not begin<=t<=end:continue
        body=bytes.fromhex(msg)
        board=int.from_bytes(body[17:25],'little')
        key=(name,board)
        require(key not in hits,'duplicate timestamp')
        hits[key]=(i,wall,t,body)
    return hits

def check(src,pairs,edges,streams,save,out):
    row=pairs[2775]
    start,end=row['front_rx'],row['rear_rx']
    times=np.sort(np.concatenate([t[1] for t in streams.values()]))
    udp=edges['f6'].copy()
    all_gaps=[]
    for p in pairs:
        a,b=sorted((p['front_rx'],p['rear_rx']))
        v=dict(seq=p['seq'],first=a,last=b)
        for name,t in [('main',times),('udp',udp)]:
            n,l,h=pause(t,a,b)
            v.update({name+'_n':n,name+'_start':l,name+'_end':h,name+'_quiet':h-l if n is not None else None})
        all_gaps.append(v)
    save(out/'双路间收包.csv',all_gaps)
    gap=all_gaps[2775]
    main=read(src,D/'raw/000015.jsonl.gz',start-200*MS,end+200*MS)
    mirror=read(src,D/'定向遥测实录/raw/000026.jsonl.gz',start,end)
    ids=np.flatnonzero((udp>start)&(udp<end))
    require(len(mirror)==len(ids)==gap['udp_n'],'coverage')
    events=[]
    for i in ids:
        k,n,b,q,wk,w,h=(int(z) for z in edges[i])
        name=('imu','state','target')[k]
        li,time,mono,payload=mirror[name,b]
        j,wall,rx,body=main[name,b]
        require(h==mono and w==time and payload==body,'payload match')
        events.append(dict(edge_row=i+1,topic=name,sequence=n,board_send=b,board_callback=q,
                           kernel_wall=wk,receive_wall=w,udp=h,main=rx,delay=rx-h,
                           udp_line=li,main_line=j,sha256=hashlib.sha256(body).hexdigest(),
                           inside=int(gap['main_start']<h<gap['main_end'])))
    save(out/'2775载荷对照.csv',events)
    individual=[]
    for name,(t,h) in streams.items():
        k=h.searchsorted(start)-1
        z=h.searchsorted(end)+1
        i=k+np.argmax(np.diff(h[k:z]))
        individual.append(dict(topic=name,board0=t[i],board1=t[i+1],host0=h[i],host1=h[i+1],
                          send_interval=t[i+1]-t[i],arrival_interval=h[i+1]-h[i],
                          overlap=max(0,min(h[i+1],end)-max(start,h[i]))))
    save(out/'2775主遥测.csv',individual)
    walls=[]
    for v in ('video2','video0'):
        records=src.file(D/f'同步影像/{v}/0000005.jsonl').read_text().splitlines()
        m=json.loads(records[383])
        require(m['sequence']==2775,'side')
        walls.append(m['host_rx_unix_ns'])
    require(np.array_equal(ids,np.flatnonzero((edges['f4']>walls[0])&(edges['f4']<walls[1]))),'kernel and reader')
    return dict(front_wall=walls[0],rear_wall=walls[1],n=len(ids),matched_pause=sum(e['inside'] for e in events),
                kernel_max_ns=int(np.diff(edges['f4'][ids]).max()),receive_max_ns=int(np.diff(udp[ids]).max()),
                main=gap['main_quiet'],max_delivery_diff=max(e['delay'] for e in events),
                min_delivery_diff=min(e['delay'] for e in events))

